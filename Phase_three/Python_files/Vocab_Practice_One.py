sentences = ["the cat sleeps", "the dog runs", "the frog jumps", "the bird sings"]

vocab = {}

for sentence in sentences:
    for word in sentence.split():
        if word not in vocab:
            vocab[word] = len(vocab)

print(vocab)
print(len(vocab))


def encode(sentence):
    IDs = []
    for word in sentence.split():
        IDs.append(vocab[word])

    return IDs

print(encode("the cat sings"))
