import torch


def softmax(x, dim):

    x = x - torch.max(x, dim = dim, keepdim = True).values
    return torch.exp(x) / torch.sum(torch.exp(x), dim = dim, keepdim = True)
    
