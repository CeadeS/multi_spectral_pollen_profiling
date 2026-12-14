from collections.abc import Sequence

import json

import datetime
import numpy as np
import os
import pickle as pkl
import time
import torch
import torch.utils.data
import torchvision
import warnings
from torch import nn
from torch.utils.data.dataloader import default_collate
from . import data
from . import transforms


from . import utils


from .bio import convert_model_class as convert_model_class, invoke_bio_functions

def train_one_epoch(model, criterion, optimizer, data_loader, device, epoch, args, model_ema=None, scaler=None,
                    num_classes=5):
    model.train()
    metric_logger = utils.MetricLogger(delimiter="  ", quiet=args.quiet)
    metric_logger.add_meter("lr", utils.SmoothedValue(window_size=1, fmt="{value}"))
    metric_logger.add_meter("img/s", utils.SmoothedValue(window_size=10, fmt="{value}"))

    header = f"Epoch: [{epoch}]"
    instance_norm = None
    for i, (image, target) in enumerate(metric_logger.log_every(data_loader, args.print_freq, header)):
        start_time = time.time()
        if isinstance(target, Sequence):
            target, _ = target
        image, target = image.to(device), target.to(device)
        
        # Apply Instance Normalization after augmentation if enabled
        if args.use_instance_norm:
            if instance_norm is None:
                instance_norm = nn.InstanceNorm2d(image.shape[1], affine=False, track_running_stats=False).to(device)
            image = instance_norm(image)
            
        with torch.cuda.amp.autocast(enabled=scaler is not None):
            output = model(image)
            loss = criterion(output, target)


        optimizer.zero_grad()
        if scaler is not None:
            scaler.scale(loss).backward()
            if args.clip_grad_norm is not None:
                # we should unscale the gradients of optimizer's assigned params if do gradient clipping
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad_norm)
            if args.bio:
                invoke_bio_functions(model)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if args.clip_grad_norm is not None:
                nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad_norm)
            optimizer.step()

        if model_ema and i % args.model_ema_steps == 0:
            model_ema.update_parameters(model)
            if epoch < args.lr_warmup_epochs:
                # Reset ema buffer to keep copying weights during warmup period
                model_ema.n_averaged.fill_(0)

        acc1, acc5 = utils.accuracy(output, target, topk=(1, min(5, num_classes)))
        batch_size = image.shape[0]
        metric_logger.update(loss=loss.item(), lr=optimizer.param_groups[0]["lr"])
        metric_logger.meters["acc1"].update(acc1.item(), n=batch_size)
        metric_logger.meters["acc5"].update(acc5.item(), n=batch_size)
        metric_logger.meters["img/s"].update(batch_size / (time.time() - start_time))


def evaluate(model, criterion, data_loader, device, args, print_freq=100, log_suffix="", write_results=None, num_classes=5,
             quiet=False):
    model.eval()
    metric_logger = utils.MetricLogger(delimiter="  ", quiet=quiet)
    header = f"Test: {log_suffix}"
    num_processed_samples = 0
   # targets, outputs, indexes = [], [], [] ### todo uncomment me and remove down
    import os
    
    
    ### remove me    
    if isinstance(write_results, str):
        
        tmp_folder = f'{write_results}_tmp'
        if not os.path.exists(tmp_folder):
            os.makedirs(tmp_folder)
        # Clear any existing batch files
        for f in os.listdir(tmp_folder):
            if f.startswith('batch_') and f.endswith('.pkl'):
                os.remove(os.path.join(tmp_folder, f))
        batch_count = 0
        print(f"Saving batch results to {tmp_folder}")
    ##############
    
    # Initialize accuracy meters to avoid attribute errors
    metric_logger.add_meter("acc1", utils.SmoothedValue(window_size=1, fmt="{global_avg:.3f}"))
    metric_logger.add_meter("acc5", utils.SmoothedValue(window_size=1, fmt="{global_avg:.3f}"))
    metric_logger.add_meter("loss", utils.SmoothedValue(window_size=1, fmt="{global_avg:.3f}"))


    
    #write_results_run_name =  os.path.join(args.output_dir,args.write_results)
 
    with torch.inference_mode():
        instance_norm = None
        for image, target in metric_logger.log_every(data_loader, print_freq, header):
            if isinstance(target, Sequence):
                target, index = target
            if args.use_instance_norm:
                if instance_norm is None:
                    instance_norm = nn.InstanceNorm2d(image.shape[1], affine=False, track_running_stats=False).to(device)
                image = instance_norm(image)

            image = image.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            output = model(image)
            if target.max() < output.shape[-1]:
                loss = criterion(output, target)
            else:
                loss = torch.tensor(0.)
            if isinstance(write_results, str):
               # outputs.append(output.detach().cpu()) ## todo uncomment me
                #targets.append(target.detach().cpu()) ## todo uncomment me
                #indexes.append(index.detach().cpu()) ## todo uncomment me
                batch_file = os.path.join(f'{write_results}_tmp', f'batch_{batch_count:06d}.pkl')
                batch_data = {
                    'outputs': output.detach().cpu().numpy(),
                    'targets': target.detach().cpu().numpy(),
                    'indexes': index.detach().cpu().numpy()
                }
                with open(batch_file, 'wb') as f:
                    pkl.dump(batch_data, f, protocol=4)  # Use protocol 4 for better compression
                batch_count += 1
            acc1, acc5 = utils.accuracy(output, target, topk=(1, min(5, num_classes)))
            # FIXME need to take into account that the datasets
            # could have been padded in distributed setup
            batch_size = image.shape[0]
            metric_logger.update(loss=loss.item())
            metric_logger.meters["loss"].update(loss.item(), n=batch_size)
            metric_logger.meters["acc1"].update(acc1.item(), n=batch_size)
            metric_logger.meters["acc5"].update(acc5.item(), n=batch_size)
            num_processed_samples += batch_size

        #if isinstance(write_results, str) and outputs: ## todo uncomment me
            #outputs = torch.cat(outputs)## todo uncomment me
            #targets = torch.cat(targets)## todo uncomment me
            #indexes = torch.cat(indexes)## todo uncomment me
            #utils.save_on_master({'outputs': outputs.numpy(),## todo uncomment me
            #          'targets': targets.numpy(),## todo uncomment me
            #          'indexes': indexes.numpy()}, open(f'{write_results_run_name}_final.pkl', 'wb'))## todo uncomment me

            
    # gather the stats from all processes

    num_processed_samples = utils.reduce_across_processes(num_processed_samples)
    
    # Skip warnings and summary if no samples were processed
    if num_processed_samples == 0:
        utils._print(f"{header} No samples in evaluation dataset", quiet=quiet)
        return 0.0, 0.0  # Return default values when no evaluation was done
        
    if (
            hasattr(data_loader.dataset, "__len__")
            and len(data_loader.dataset) != num_processed_samples
            and torch.distributed.get_rank() == 0
    ):
        # See FIXME above
        warnings.warn(
            f"It looks like the dataset has {len(data_loader.dataset)} samples, but {num_processed_samples} "
            "samples were used for the validation, which might bias the results. "
            "Try adjusting the batch size and / or the world size. "
            "Setting the world size to 1 is always a safe bet."
        )

    metric_logger.synchronize_between_processes()

    utils._print(f"{header} Acc@1 {metric_logger.acc1.global_avg:.3f} Acc@5 {metric_logger.acc5.global_avg:.3f}", quiet=quiet)
    return metric_logger.acc1.global_avg, metric_logger.loss.global_avg


def training(args, write_results_run_name=None):
    if args.tune:
        from ray.air import session, RunConfig
    device = torch.device(args.device)
    train_dir = os.path.join(args.data_path, "train")
    val_dir = os.path.join(args.data_path, "val")
    utils._print(f"crossval: n={args.n_crossval} split={args.n_crossval_split} seed={args.DS_RANDOM_SEED}", args.quiet)
    dataset, dataset_test, train_sampler, test_sampler = data.load_data(train_dir, val_dir, args)

    collate_fn = None
    
    # Modified section for determining number of classes
    if args.test_only and args.resume:
        # When in test-only mode with a checkpoint, try to get classes from the checkpoint
        utils._print("Test-only mode: Attempting to determine number of classes from the checkpoint", quiet=args.quiet)
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        
        # Try to get information from the last layer directly from the state dict
        fc_weight_key = [k for k in checkpoint["model"].keys() if k.endswith('.weight') and 'fc' in k]
        if fc_weight_key:
            key = fc_weight_key[0]
            num_classes = checkpoint["model"][key].size(0)
            utils._print(f"Detected {num_classes} classes from model weights", quiet=args.quiet)
        elif args.n_classes is not None:
            num_classes = args.n_classes
            utils._print(f"Using provided n_classes: {num_classes}", quiet=args.quiet)
        else:
            utils._print("Could not determine number of classes from checkpoint", quiet=args.quiet)
            num_classes = max(len(dataset.classes), len(dataset_test.classes))
    elif args.n_classes is not None and isinstance(args.n_classes, int):
        num_classes = args.n_classes
    elif isinstance(dataset.classes[0], int):
        num_classes = max(max(dataset.classes) + 1, max(dataset_test.classes) + 1)
        print('classes train, test:', len(dataset.classes), len(dataset_test.classes))
    else:
        num_classes = max(len(dataset.classes), len(dataset_test.classes))
        print('classes train, test:', len(dataset.classes), len(dataset_test.classes))

    mixup_transforms = []
    if args.mixup_alpha > 0.0:
        mixup_transforms.append(transforms.RandomMixup(num_classes, p=1.0, alpha=args.mixup_alpha))
    if args.cutmix_alpha > 0.0:
        mixup_transforms.append(transforms.RandomCutmix(num_classes, p=1.0, alpha=args.cutmix_alpha))
    if mixup_transforms:
        mixupcutmix = torchvision.transforms.RandomChoice(mixup_transforms)
        utils._print("Using MixUp/CutMix", quiet=args.quiet)

        def collate_fn(batch):
            return mixupcutmix(*default_collate(batch))

    data_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=train_sampler,
        num_workers=args.workers,
        pin_memory=True,
        collate_fn=collate_fn,
    )
    data_loader_test = torch.utils.data.DataLoader(
        dataset_test, batch_size=args.test_batch_size, sampler=test_sampler, num_workers=args.workers, pin_memory=True
    )

    utils._print("Creating model", quiet=args.quiet)
    utils._print(f"{args.model}, weights={args.weights}", quiet=args.quiet)
    if args.make_bio:
        convert_model_class(torchvision.models.get_model(args.model, weights=args.weights,
                                         num_classes=num_classes if args.weights is None else 1000))
    model = torchvision.models.get_model(args.model, weights=args.weights,
                                         num_classes=num_classes if args.weights is None else 1000)


    if not args.weights is None:
        # print("Replacing Head with new Linear Layer with scaled weights.")
        for param in model.parameters():
            param.requires_grad = False
        # TODO remove RESNET FIX

        utils._print(f"Selected layer {list(model.modules())[-1]} for replacement", quiet=args.quiet)
        cl = list(model.modules())[-1]
        new_cl = torch.nn.Linear(cl.in_features, num_classes)  ## use fc or cl
        # new_cl.weight.data = new_cl.weight.data / new_cl.weight.data.mean() * cl.weight.data.mean()
        # new_cl.bias.data = new_cl.bias.data / new_cl.bias.data.mean() * cl.bias.data.mean()
        cl.weight.data = new_cl.weight.data
        cl.bias.data = new_cl.bias.data
        cl.out_features = num_classes
        model.num_classes = num_classes
        for param in cl.parameters():
            param.requires_grad = True
            
            
    ### manipulate input channels if necessary
    if args.input_channels != 3:
        #print("Creating 24 CHANNELS")
        model.conv1 = torch.nn.Conv2d(args.input_channels, model.conv1.out_channels, kernel_size=model.conv1.kernel_size, stride=model.conv1.stride, padding=model.conv1.padding, bias=model.conv1.bias)

    model.to(device)

    if args.distributed and args.sync_bn:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)

    if args.compet_learning:
        compet_config = json.load(open("compet.json"))
        from .competLoss import get_compet_function

        utils._print("Using Competitive Learning Regularization", quiet=args.quiet)
        criterion1 = get_compet_function(**compet_config['compet_args']).apply
        criterion2 = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
        criterion = lambda x, y: criterion1(x) + criterion2(x, y)
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    custom_keys_weight_decay = []
    if args.bias_weight_decay is not None:
        custom_keys_weight_decay.append(("bias", args.bias_weight_decay))
    if args.transformer_embedding_decay is not None:
        for key in ["class_token", "position_embedding", "relative_position_bias_table"]:
            custom_keys_weight_decay.append((key, args.transformer_embedding_decay))
    parameters = utils.set_weight_decay(
        model,
        args.weight_decay,
        norm_weight_decay=args.norm_weight_decay,
        custom_keys_weight_decay=custom_keys_weight_decay if len(custom_keys_weight_decay) > 0 else None,
    )

    opt_name = args.opt.lower()
    if opt_name.startswith("sgd"):
        optimizer = torch.optim.SGD(
            parameters,
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
            nesterov="nesterov" in opt_name,
        )
    elif opt_name == "rmsprop":
        optimizer = torch.optim.RMSprop(
            parameters, lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay, eps=0.0316, alpha=0.9
        )
    elif opt_name == "adamw":
        optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=args.weight_decay)
    else:
        raise RuntimeError(f"Invalid optimizer {args.opt}. Only SGD, RMSprop and AdamW are supported.")

    scaler = torch.cuda.amp.GradScaler() if args.amp else None

    args.lr_scheduler = args.lr_scheduler.lower()
    if args.lr_scheduler == "steplr":
        main_lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.lr_step_size, gamma=args.lr_gamma)
    elif args.lr_scheduler == "cosineannealinglr":
        main_lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs - args.lr_warmup_epochs, eta_min=args.lr_min
        )
    elif args.lr_scheduler == "exponentiallr":
        main_lr_scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=args.lr_gamma)
    else:
        raise RuntimeError(
            f"Invalid lr scheduler '{args.lr_scheduler}'. Only StepLR, CosineAnnealingLR and ExponentialLR "
            "are supported."
        )

    if args.lr_warmup_epochs > 0:
        if args.lr_warmup_method == "linear":
            warmup_lr_scheduler = torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=args.lr_warmup_decay, total_iters=args.lr_warmup_epochs
            )
        elif args.lr_warmup_method == "constant":
            warmup_lr_scheduler = torch.optim.lr_scheduler.ConstantLR(
                optimizer, factor=args.lr_warmup_decay, total_iters=args.lr_warmup_epochs
            )
        else:
            raise RuntimeError(
                f"Invalid warmup lr method '{args.lr_warmup_method}'. Only linear and constant are supported."
            )
        lr_scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup_lr_scheduler, main_lr_scheduler], milestones=[args.lr_warmup_epochs]
        )
    else:
        lr_scheduler = main_lr_scheduler

    model_without_ddp = model
    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu])
        model_without_ddp = model.module

    model_ema = None
    if args.model_ema:
        # Decay adjustment that aims to keep the decay independent of other hyper-parameters originally proposed at:
        # https://github.com/facebookresearch/pycls/blob/f8cd9627/pycls/core/net.py#L123
        #
        # total_ema_updates = (Dataset_size / n_GPUs) * epochs / (batch_size_per_gpu * EMA_steps)
        # We consider constant = Dataset_size for a given dataset/setup and omit it. Thus:
        # adjust = 1 / total_ema_updates ~= n_GPUs * batch_size_per_gpu * EMA_steps / epochs
        adjust = args.world_size * args.batch_size * args.model_ema_steps / args.epochs
        alpha = 1.0 - args.model_ema_decay
        alpha = min(1.0, alpha * adjust)
        model_ema = utils.ExponentialMovingAverage(model_without_ddp, device=device, decay=1.0 - alpha)

    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        model_without_ddp.load_state_dict(checkpoint["model"])
        utils._print(f"Model {args.resume} loaded", quiet=args.quiet)
        if not args.test_only:
            optimizer.load_state_dict(checkpoint["optimizer"])
            lr_scheduler.load_state_dict(checkpoint["lr_scheduler"])
        args.start_epoch = checkpoint["epoch"] + 1
        if model_ema:
            model_ema.load_state_dict(checkpoint["model_ema"])
        if scaler:
            scaler.load_state_dict(checkpoint["scaler"])

    if args.test_only:
        # We disable the cudnn benchmarking because it can noticeably affect the accuracy
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        utils._print('Test only', quiet=args.quiet)
        if model_ema:
            acc = evaluate(model_ema, criterion, data_loader_test, device=device,args=args, log_suffix="EMA",
                           write_results=args.write_results, num_classes=num_classes, quiet=args.quiet)
        else:
            acc = evaluate(model, criterion, data_loader_test, device=device,args=args,  write_results=args.write_results,
                           num_classes=num_classes, quiet=args.quiet)
        return

    utils._print("Start training", quiet=args.quiet)
    start_time = time.time()
    accs = []
    for epoch in range(args.start_epoch, args.epochs):
        if args.weights is not None:
            if epoch > args.cl_freeze_ep:
                if not args.quiet: utils._print(f"Training Whole Model enabled at ep. {epoch}", quiet=args.quiet)
                for param in model.parameters():
                    param.requires_grad = True
        if args.distributed:
            train_sampler.set_epoch(epoch)
        train_one_epoch(model, criterion, optimizer, data_loader, device, epoch, args, model_ema, scaler,
                        num_classes=num_classes)
        lr_scheduler.step()
        acc, loss = evaluate(model, criterion, data_loader_test, device=device,args=args, num_classes=num_classes, quiet=args.quiet)
        if model_ema:
            ema_acc = evaluate(model_ema, criterion, data_loader_test, device=device,args=args,  log_suffix="EMA",
                               num_classes=num_classes, quiet=args.quiet)
        if args.output_dir is not None and args.montecarlo_subsampling == -1:
            checkpoint = {
                "model": model_without_ddp.state_dict(),
                "optimizer": optimizer.state_dict(),
                "lr_scheduler": lr_scheduler.state_dict(),
                "epoch": epoch,
                "args": args,
            }
            if model_ema:
                checkpoint["model_ema"] = model_ema.state_dict()
            if scaler:
                checkpoint["scaler"] = scaler.state_dict()
            if args.output_dir is not None:
                utils.save_on_master(checkpoint, os.path.join(args.output_dir, f"model_{epoch}.pth"))
                utils.save_on_master(checkpoint, os.path.join(args.output_dir, "checkpoint.pth"))
        accs.append(acc)
        if args.tune:
            session.report(
                {"accuracy": acc, "val_loss":loss},
            )
    else:
        if args.write_results is not None and args.output_dir is not None:  ## important because this is unaltered!!! do not take the argument write_results

            write_results_run_name =  os.path.join(args.output_dir,args.write_results)
            utils._print(f"Writing final evaluation outputs to disk.", quiet=args.quiet)
            evaluate(model, criterion, data_loader_test, device=device,args=args, num_classes=num_classes, quiet=args.quiet,
                     write_results=f"{write_results_run_name}_final")
    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    utils._print(f"Training time {total_time_str}, best accuracy was {max(accs)} at Epoch {np.argmax(accs)}",
           quiet=args.quiet)
    return accs


def main(args):
    # Create the output directory if it doesn't exist
    if args.output_dir is not None:
        os.makedirs(args.output_dir, exist_ok=True)
    
    # Ensure we don't enable more than one exclusive method
    count_exclusive = 0
    if args.montecarlo_subsampling != -1:
        count_exclusive += 1
    if args.n_crossval is not None and args.n_crossval_split == -1:
        count_exclusive += 1
    if args.perform_repetition > 0:
        count_exclusive += 1

    # If more than one is triggered, raise an error
    assert count_exclusive <= 1, (
        "Error: You have enabled more than one exclusive method. "
        "Only one of [montecarlo_subsampling, k-fold crossval, repetition] is allowed."
    )

    # Continue init
    args.DS_RANDOM_SEED = 3
    utils.init_distributed_mode(args)
    utils._print(args)
    if args.use_deterministic_algorithms:
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)
    else:
        torch.backends.cudnn.benchmark = True

    if args.output_dir is not None:
        utils.mkdir(args.output_dir)

    # Now call each method if triggered
    if args.montecarlo_subsampling != -1:
        perform_montecarlo_subsampling(args)
        return

    if args.n_crossval is not None and args.n_crossval_split == -1:
        perform_k_fold_crossvalidation(args)
        return

    if args.perform_repetition > 0:
        fancy_primes = [13, 101, 73, 313, 919]
        chosen_seeds = fancy_primes[:args.perform_repetition]
        perform_repetition(args, seeds=chosen_seeds)
        return

    # Otherwise do normal training
    acc = training(args)
    if args.output_dir is not None:
        utils.save_on_master(acc, os.path.join(args.output_dir, "training_results_finished.pkl"))



def perform_k_fold_crossvalidation(args):
    utils._print(
        f"Perfomring automatic K-fold_corss_validation n={args.n_crossval}")
    accs = []
    from tqdm.auto import tqdm
    with tqdm(total=args.n_crossval, position=0, leave=True) as pbar:
        for fold in range(args.n_crossval):
            utils._print(f"Running {fold} of  n={args.n_crossval}")
            accs.append(training(args))
            if args.output_dir is not None:
                utils.save_on_master(accs, os.path.join(args.output_dir, f'crossvalidation_unfinished.pkl'))
            accsarr = np.array(accs)
            best_accs = accsarr.max(axis=1)
            best_epochs = accsarr.argmax(axis=1)
            pbar.set_postfix(mean_acc=best_accs.mean(), std_acs=best_accs.std(), mean_ep=best_epochs.mean())
            pbar.update()
    if args.output_dir is not None:
        utils.save_on_master(accs, os.path.join(args.output_dir, f'crossvalidation_finished.pkl'))
    accsarr = np.array(accs)
    best_accs = accsarr.max(axis=1)
    best_epochs = accsarr.argmax(axis=1)
    utils._print("#" * 150)
    utils._print("#" * 150)
    utils._print(
        f"Mean Acc {best_accs.mean():3.4f} at std {best_accs.std():3.4f} epo {best_epochs.mean():3.0f}          ")
    utils._print("Z" * 150)
    utils._print("Z" * 150)

def perform_repetition(args, seeds):
    import copy
    import numpy as np
    
    all_accs = []
    for seed in seeds:
        # Make a shallow copy of args so we can override just the seed
        run_args = copy.copy(args)
        run_args.DS_RANDOM_SEED = seed
        
        # If we want each seed's results written to a separate file, we can
        # adjust write_results_run_name here (optional)
        write_results_run_name = None
        if run_args.write_results:
            # For clarity, you can add seed name in the file
            write_results_run_name = f"{run_args.write_results}_seed_{seed}"

        # training(...) returns an array of accuracies for each epoch
        accs = training(run_args, write_results_run_name=write_results_run_name)
        all_accs.append(accs)
    
    # Calculate last-epoch accuracy and max accuracy per run
    last_accs = [acc[-1] for acc in all_accs]
    max_accs = [max(acc) for acc in all_accs]
    
    # Print results
    utils._print("Results from repeated runs:", quiet=args.quiet)
    utils._print(
        f"Mean last Acc {np.mean(last_accs):.4f} ± {np.std(last_accs):.4f}\n"
        f"Mean max Acc  {np.mean(max_accs):.4f} ± {np.std(max_accs):.4f}",
        quiet=args.quiet
    )
    
    # If user wants to write results, store entire trajectories
    if args.output_dir is not None:
        data_to_save = {
            "all_accs": all_accs,
            "last_accs": last_accs,
            "max_accs": max_accs,
        }
        utils.save_on_master(
            data_to_save,
            os.path.join(args.output_dir, "repetition_results.pkl")
        )

def perform_montecarlo_subsampling(args):
    args.DS_RANDOM_SEED = torch.randint(0, 2048, (1,)).item()
    utils._print(
        f"Using Montecarlo Subsampling n={args.montecarlo_subsampling} runs with random seed {args.DS_RANDOM_SEED}")
    accs = []
    from tqdm.auto import tqdm
    with tqdm(total=args.montecarlo_subsampling, position=0, leave=True) as pbar:
        for run in range(args.montecarlo_subsampling):
            args.DS_RANDOM_SEED = run*args.DS_RANDOM_SEED
            accs.append(training(args, write_results_run_name=f"{args.write_results}_run_{run}"))
            if args.output_dir is not None:
                utils.save_on_master(accs, os.path.join(args.output_dir, f'montecarlo_eval_unfinished.pkl'))
            accsarr = np.array(accs)
            best_accs = accsarr.max(axis=1)
            best_epochs = accsarr.argmax(axis=1)
            pbar.set_postfix(mean_acc=best_accs.mean(), std_acs=best_accs.std(), mean_ep=best_epochs.mean())
            pbar.update()
    if args.output_dir is not None:
        utils.save_on_master(accs, os.path.join(args.output_dir, f'montecarlo_eval_finished.pkl'))
    accsarr = np.array(accs)
    best_accs = accsarr.max(axis=1)
    best_epochs = accsarr.argmax(axis=1)
    utils._print("#" * 150)
    utils._print("#" * 150)
    utils._print(
        f"Mean Acc {best_accs.mean():3.4f} at std {best_accs.std():3.4f} epo {best_epochs.mean():3.0f}          ")
    utils._print("Z" * 150)
    utils._print("Z" * 150)


def config_to_args(_args, config):
    for key, value in config.items():
        try:
            getattr(_args, key)
        except:
            print(f'attribute {key} not found')
        pass
        setattr(_args, key, value)
    return _args
def tune_classification(args, config):
    ## Fancy Tuning Part

    from ray import tune
    from ray.air import session, RunConfig
    from ray.tune.schedulers import ASHAScheduler
    import copy

    # Ray runs every trial in its own working directory: make file paths absolute.
    config = dict(config)
    for key in ("data_path", "data_path_val", "info_path", "info_path_val", "stats"):
        for target in (config, vars(args)):
            value = target.get(key)
            if isinstance(value, str) and os.path.exists(value):
                target[key] = os.path.abspath(value)

    def train_fn(config):
        _args = copy.copy(args)
        for key, value in config.items():
            if not hasattr(_args, key):
                print(f'attribute {key} not found')
            setattr(_args, key, value)
        if "test_batch_size" not in config:
            _args.test_batch_size = _args.batch_size  # follow the sampled batch size
        main(_args)

    scheduler = ASHAScheduler(
        time_attr='training_iteration',
        max_t=config['max_num_epochs'],
        grace_period=10,
        reduction_factor=3,
        brackets=1,

    )
    trainable_with_resources = tune.with_resources(train_fn,
                                                   dict(
                                                       cpu=config['cpus'],
                                                       gpu=config['gpus_per_trial'],
                                                   ))
    tuner = tune.Tuner(
        trainable_with_resources,
        param_space=config,
        run_config=RunConfig(
            name="eval_sgd",
            verbose=1,
        ),
        tune_config=tune.TuneConfig(
            metric='accuracy',
            mode='max',
            scheduler=scheduler,
            num_samples=config['num_samples']),  #
    )
    result_grid = tuner.fit()
    best_result = result_grid.get_best_result()
    df = result_grid.get_dataframe()
    print("################")
    print("######EVAL######")
    print("################")
    print(df.accuracy.mean(), df.accuracy.std())
    print(list(df.accuracy))
    print(f"Best trial config: {best_result.config}")
    print(f"Best trial final validation accuracy: {best_result.metrics['accuracy']}")
    print(config)