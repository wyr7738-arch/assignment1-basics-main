import importlib.metadata
import time
from .bpe import train_bpe
import pickle

if __name__ == "__main__":
    try:
        __version__ = importlib.metadata.version("cs336_basics")
        # BPE分词器示例
        # test = """low low low low low lower lower widest widest widest newest newest newest newest newest newest"""

        # test = """abc!abc!abc!xbc!xbc!abd"""

        # vocal, merge = train_bpe(test, vocab_size, special_tokens)
    except importlib.metadata.PackageNotFoundError:
        pass
    start_time = time.perf_counter()
    vocab, merge = train_bpe(input_path = "data/TinyStoriesV2-GPT4-train.txt", vocab_size=10000, special_tokens=['<|endoftext|>'])
    end_time = time.perf_counter()
    # 保存vocab词典
    with open("data/tiny_vocab.pkl", "wb") as f:
        pickle.dump(vocab, f)
    # 保存merge列表
    with open("data/tiny_merges.pkl", "wb") as f:
        pickle.dump(merge, f)
    print(end_time - start_time)
    print(len(vocab),len(merge))
