from .trainfunc import main, tune_classification, config_to_args

def get_args_parser(add_help=True):
    import argparse

    parser = argparse.ArgumentParser(description="PyTorch Classification Training", add_help=add_help)

    parser.add_argument("--data-path", default=r"CIFAR100", type=str,
                        help="dataset path; if using standard datasets 'data_path ' is the name MNIST, CIFAR10, CIFAR100 and info-path is the root directory")
    parser.add_argument("--info-path", default=r"../../../data", type=str,
                        help="path to metadata.tsv")
    parser.add_argument("--info-path-val", default=None, type=str,
                        help="path to metadata.tsv if eval split is provided")

    parser.add_argument("--data-path-val", default=None, type=str, help="optional zip path for validation dataset")
    parser.add_argument(
        "--eval-proportion", default=0.2, type=float, help="eval_propotion is in [0,1]"
    )
    parser.add_argument(
        "--grey-to-rgb",
        dest="g2r",
        help="Convert one channel to three",
        action="store_true",
    )

    parser.add_argument(
        "--lkey", default="sid", type=str, help="key in metadata to use as label"
    )
    parser.add_argument(
        "--fkey", default="filename", type=str, help="key in metadata to use as label"
    )
    parser.add_argument("--model", default="resnet18", type=str, help="model name")
    parser.add_argument("--device", default="cuda", type=str, help="device (Use cuda or cpu Default: cuda)")
    parser.add_argument(
        "-b", "--batch-size", default=32, type=int, help="images per gpu, the total batch size is $NGPU x batch_size"
    )
    parser.add_argument(
        "-tb", "--test-batch-size", default=None, type=int, help="images per gpu, the total batch size is $NGPU x batch_size"
    )
    parser.add_argument("--epochs", default=90, type=int, metavar="N", help="number of total epochs to run")
    parser.add_argument(
        "-j", "--workers", default=2, type=int, metavar="N", help="number of data loading workers (default: 16)"
    )
    parser.add_argument("--opt", default="sgd", type=str, help="optimizer")
    parser.add_argument("--lr", default=0.1, type=float, help="initial learning rate")
    parser.add_argument("--momentum", default=0.9, type=float, metavar="M", help="momentum")
    parser.add_argument(
        "--wd",
        "--weight-decay",
        default=1e-4,
        type=float,
        metavar="W",
        help="weight decay (default: 1e-4)",
        dest="weight_decay",
    )
    parser.add_argument(
        "--norm-weight-decay",
        default=None,
        type=float,
        help="weight decay for Normalization layers (default: None, same value as --wd)",
    )
    parser.add_argument(
        "--bias-weight-decay",
        default=None,
        type=float,
        help="weight decay for bias parameters of all layers (default: None, same value as --wd)",
    )
    parser.add_argument(
        "--transformer-embedding-decay",
        default=None,
        type=float,
        help="weight decay for embedding parameters for vision transformer models (default: None, same value as --wd)",
    )
    parser.add_argument(
        "--label-smoothing", default=0.0, type=float, help="label smoothing (default: 0.0)", dest="label_smoothing"
    )
    parser.add_argument("--mixup-alpha", default=0.0, type=float, help="mixup alpha (default: 0.0)")
    parser.add_argument("--cutmix-alpha", default=0.0, type=float, help="cutmix alpha (default: 0.0)")
    parser.add_argument("--lr-scheduler", default="steplr", type=str, help="the lr scheduler (default: steplr)")
    parser.add_argument("--lr-warmup-epochs", default=0, type=int, help="the number of epochs to warmup (default: 0)")
    parser.add_argument(
        "--lr-warmup-method", default="constant", type=str, help="the warmup method (default: constant)"
    )
    parser.add_argument("--lr-warmup-decay", default=0.01, type=float, help="the decay for lr")
    parser.add_argument("--lr-step-size", default=30, type=int, help="decrease lr every step-size epochs")
    parser.add_argument("--lr-gamma", default=0.1, type=float, help="decrease lr by a factor of lr-gamma")
    parser.add_argument("--lr-min", default=0.0, type=float, help="minimum lr of lr schedule (default: 0.0)")
    parser.add_argument("--print-freq", default=10, type=int, help="print frequency")
    parser.add_argument("--output-dir", default=None, type=str, help="path to save outputs")
    parser.add_argument("--resume", default="", type=str, help="path of checkpoint")
    parser.add_argument("--selected_channels", default=None, type=str, help="None if no Channels are selected. Else e.g. [0, 1, 3]. Must eval to List")

    parser.add_argument("--start-epoch", default=0, type=int, metavar="N", help="start epoch")

    parser.add_argument("--perform-repetition", default=0, type=int, metavar="N", help="uses random seed initialisation repetitions as evaluation technique.")
    
    parser.add_argument(
        "--cache-dataset",
        dest="cache_dataset",
        help="Cache the datasets for quicker initialization. It also serializes the transforms",
        action="store_true",
    )
    parser.add_argument(
        "--sync-bn",
        dest="sync_bn",
        help="Use sync batch norm",
        action="store_true",
    )
    parser.add_argument(
        "--quiet",
        dest="quiet",
        help="Reduce outputs",
        action="store_true",
    )
    parser.add_argument(
        "--test-only",
        dest="test_only",
        help="Only test the model",
        action="store_true",
    )
    parser.add_argument("--auto-augment", default=None, type=str, help="auto augment policy (default: None)")

    parser.add_argument("--ra-magnitude", default=9, type=int, help="magnitude of auto augment policy")
    parser.add_argument("--montecarlo-subsampling", default=-1, type=int,
                        help="-1 is disabled, number of runs using montecarlo subsampling")
    parser.add_argument("--augmix-severity", default=3, type=int, help="severity of augmix policy")
    parser.add_argument("--n-cl", default=3, type=int, help="severity of augmix policy")
    parser.add_argument("--random-erase", default=0.0, type=float, help="random erasing probability (default: 0.0)")

    # Mixed precision training parameters
    parser.add_argument("--amp", action="store_true", help="Use torch.cuda.amp for mixed precision training")

    # distributed training parameters
    parser.add_argument("--world-size", default=1, type=int, help="number of distributed processes")
    parser.add_argument("--dist-url", default="env://", type=str, help="url used to set up distributed training")
    parser.add_argument(
        "--model-ema", action="store_true", help="enable tracking Exponential Moving Average of model parameters"
    )
    parser.add_argument(
        "--model-ema-steps",
        type=int,
        default=32,
        help="the number of iterations that controls how often to update the EMA model (default: 32)",
    )
    parser.add_argument(
        "--model-ema-decay",
        type=float,
        default=0.99998,
        help="decay factor for Exponential Moving Average of model parameters (default: 0.99998)",
    )
    parser.add_argument(
        "--use-deterministic-algorithms", action="store_true", help="Forces the use of deterministic algorithms only."
    )
    parser.add_argument(
        "--interpolation", default="bilinear", type=str, help="the interpolation method (default: bilinear)"
    )
    parser.add_argument(
        "--write-results", default=None, type=str, help="write Results to disk, is used when test_only or repe"
    )
    parser.add_argument(
        "--val-resize-size", default=256, type=int, help="the resize size used for validation (default: 256)"
    )
    parser.add_argument(
        "--val-crop-size", default=224, type=int, help="the central crop size used for validation (default: 224)e"
    )
    parser.add_argument(
        "--train-crop-size", default=224, type=int, help="the random crop size used for training (default: 224)  negative value refer to center crop without resiz"
    )
    parser.add_argument(
        "--cl-freeze-ep", default=0, type=int, help="number of epochs the classifier is frozen for fine tuning"
    )
    parser.add_argument("--clip-grad-norm", default=None, type=float, help="the maximum gradient norm (default None)")
    parser.add_argument("--ra-sampler", action="store_true", help="whether to use Repeated Augmentation in training")
    parser.add_argument(
        "--ra-reps", default=3, type=int, help="number of repetitions for Repeated Augmentation (default: 3)"
    )
    parser.add_argument("--weights", default=None, type=str, help="the weights enum name to load")
    parser.add_argument(
        "--load-tiff", action="store_true", help="enable loading tiff files from the zip archive"
    )
    parser.add_argument("--im-dtype", default='np.uint8', type=str, help="usually 'np.uint8' but 'np.int32' for scientific tiffs, can be any. must eval to numpy dtype")
    parser.add_argument(
        "--compet_learning", action="store_true",
        help="Use competitive learning regularization: use args in compet.json"
    )
    parser.add_argument(
        "--stratified-sampling-groups", default=None, type=str,
        help="string must eval() to list of column names in meta data file"
    )
    parser.add_argument(
        "--sample-count", default=5, type=int, help="string must eval() to list of column names in meta data file"
    )

    parser.add_argument(
        "--custom-split-method", default=None, type=str, help="split function must eval to imported or defined function"
    )

    parser.add_argument(
        "--n-crossval-split", default=-1, type=int, help="cross validation split with number n"
    )

    parser.add_argument(
        "--n-crossval", default=None, type=int, help="number of cross validation splits"
    )

    parser.add_argument(
        "--make-bio", action="store_true", help="use Bionet Implementation"
    )

    parser.add_argument("--tune", action="store_true", help="Use parameter Tuning")

    parser.add_argument(
        "--data-reduction-to", default=None, type=float, help="float value giving a fraction the data amount is randomly undersampled to"
    )
    parser.add_argument(
        "--original-split", action="store_true",
        help="use original data splits"
    )

    parser.add_argument("-c", "--cfg", dest = "config", type=str, default=None,
                        help="Path to the config file")
    
    parser.add_argument("--stats", dest = "stats", type=str, default="IMAGENET",
                        help="Names [IMAGENET, CIFAR] or a filename")
                        
    parser.add_argument("--preset", dest = "preset", type=str, default="DefaultClassification",
                        help="select default or your own.")    
    
    parser.add_argument(
        "--input-channels", default=3, type=int, help="number of input channels"
    )

    parser.add_argument(
        "--n-classes", default=None, type=int, help="If not set, get from dataset"
    )

    parser.add_argument(
        "--use-instance-norm",
        action="store_true",
        help="Use Instance Normalization (default: False)"
    )

    parser.add_argument(
        "--use-spectral-jitter",
        action="store_true",
        help="Use Spectral Jitter Augmentation (default: False)"
    )
    return parser


def train():
    import importlib

    args = get_args_parser().parse_args()

    if args.config:
        print(f"Loading Config {args.config}")
        vars = {}
        exec(open(args.config,'r').read(),  vars)
        config = vars.get('config')
        assert config is not None
        print(args)
        args = config_to_args(args, config)

    print(args)

    if args.test_batch_size is None:
        args.test_batch_size = args.batch_size

    if isinstance(args.selected_channels, list):
        assert len(args.selected_channels) == args.input_channels
        pass
    elif args.selected_channels is not None:
        assert (len(eval(args.selected_channels)) == args.input_channels)
        args.selected_channels = eval(args.selected_channels)

    if args.tune == False:
        main(args)

    else:
        tune_classification(args, config)

if __name__ == "__main__":
    train()
