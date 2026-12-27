import torch

def sample(scores, temperature=1.0, top_k=0, top_p=1.0):
    if temperature == 0:
        return torch.argmax(scores).item()

    scores = scores / temperature

    if top_k > 0:
        best_scores, best_ids = torch.topk(scores, top_k)
        smallest = best_scores[-1]
        scores = scores.masked_fill(scores < smallest, float('-inf'))

    if top_p < 1.0:
        probs = torch.softmax(scores, dim=-1)
        sorted_probs, sorted_ids = torch.sort(probs, descending=True)
        total_before = torch.cumsum(sorted_probs, dim=-1) - sorted_probs
        ids_to_remove = sorted_ids[total_before >= top_p]
        scores[ids_to_remove] = float('-inf')

    probs = torch.softmax(scores, dim=-1)


    return torch.multinomial(probs, num_samples=1).item()

if __name__ == '__main__':
    scores = torch.tensor([2.0, 1.0, 0.0, -1.0])

    for temperature, top_k in [(0, 0), (1.0, 0), (0.5, 0), (1.0, 2)]:
        counts = [0, 0, 0, 0]

        for i in range(1000):
            token = sample(scores, temperature=temperature, top_k=top_k)
            counts[token] += 1

        print("temperature", temperature, "top_k", top_k, "->", counts)

