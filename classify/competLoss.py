import torch

class LobatschewskiFunktion(torch.jit.ScriptModule):
    """
    Implements the Lobatschewski Activation Function
    """
    # form 0.5 sum_ninN( 1/n**2 * sin(2*n * x))
    #      0.5 sum_ninN( div    * sin(prod * x))
    def __init__(self, N: int = 500):
        super(LobatschewskiFunktion, self).__init__()
        arange = torch.arange(start=1,end=N+1,step=1).clone()
        self.div    =  torch.nn.Parameter((1 / (arange*arange)).unsqueeze(-1), requires_grad=False)
        self.prod   = torch.nn.Parameter((2 * arange).unsqueeze(-1), requires_grad=False)
        
    def forward(self, x: torch.Tensor):
        div = self.div
        prod = self.prod

        s = x.shape
        x = x.flatten(0)
        
        return (0.5 * (div * torch.sin(prod * x)).sum(dim=0)).view(s)



def get_compet_function(target_activation=0.1, scaling_rate=1.0, s_mul=0.5,compet_winner_weight=1.0, normalize=False, activation="relu", loss_weight = 1.0, **kwargs):
    if activation.lower() == 'lob':
        activation = LobatschewskiFunktion().cuda()
    elif activation.lower() == 'relu':
        activation = torch.nn.ReLU()
    elif activation.lower() == 'softmax':
        activation = torch.nn.Softmax()
    else:
        print(f"activation {activation} not supported")
        raise NotImplementedError()
        
    class compet_function(torch.autograd.Function):        
        @staticmethod
        def forward(ctx, logits, Y=None):
            activations = activation(logits)
            ctx.save_for_backward(activations)  
            result = activations             
            return result.sum()

        @staticmethod
        def backward(ctx, grad_output):
            ##print(grad_output)
            inputs, = ctx.saved_tensors   
            ##print("input shape:",input.shape )

            output = inputs - inputs.mean(dim=1, keepdim=True) - inputs.std(dim=1, keepdim=True) * .5
            output = torch.clamp(output, 0,10)
            output = torch.where(output==output.max(dim=-1, keepdim=True).values, -output* compet_winner_weight, output)
            #output = torch.clamp(input, -1,0)

            scaling_loss = (inputs-target_activation) * (inputs-target_activation)


            ##print(output.mean(), scaling.mean())
            
            if normalize:
                output =  scaling_loss *  output.mean() / scaling_loss.mean()

            ##print(output.mean(), scaling.mean())

            return loss_weight * (output + scaling_loss * scaling_rate ), None
        
    return compet_function
