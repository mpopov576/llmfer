import torch

class LayerCache:
    def __init__(self):
        self.k = None
        self.v = None

    def update(self, k, v):
        if self.k is None and self.v is None:
            self.k = k
            self.v = v
            return self.k, self.v

        self.k = torch.cat((self.k, k), dim=2)
        self.v = torch.cat((self.v, v), dim=2)

        return self.k, self.v

    def length(self):
        if self.k is None:
            return 0
        return self.k.shape[2]





if __name__ == "__main__":
    cache = LayerCache()

    k, v = cache.update(torch.randn(1, 3, 5, 64), torch.randn(1, 3, 5, 64))
    print("after the prompt:", k.shape, v.shape)

    k, v = cache.update(torch.randn(1, 3, 1, 64), torch.randn(1, 3, 1, 64))
    print("after one token: ", k.shape, v.shape)
