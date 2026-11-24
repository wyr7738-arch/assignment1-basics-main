import pickle
import regex as re
import time
import numpy as np
import os

PAT =  r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
class Tokenizer:
    # 初始化，接收参数,vocab:字典 {ID: bytes},merge:[]
    def __init__(self, vocab, merges, special_tokens=None):
        self.merges = merges
        self.special_tokens = special_tokens

        if special_tokens is not None:
            # 把所有vocab的值转为集合，提高查找速度
            values = set(vocab.values())

            for token in special_tokens:
                b_token = token.encode("utf-8")
                if b_token not in values:
                    new_id = len(vocab)
                    vocab[new_id] = b_token
                    values.add(b_token)
        self.vocab = vocab

        # 构建反向词表：byte->id，方便快速查表
        self.byte_to_id = {v:k for k,v in self.vocab.items()}

        # 将merges转为字典形式，方便查找合并优先级
        self.merge_ranks = {pair: i for i,pair in enumerate(self.merges)}

    # 加载词表和合并列表以及特殊标记
    @classmethod
    def from_files(cls, vocab_filepath, merges_filepath, special_tokens = None):
        with open(vocab_filepath,"rb") as f:
            vocab = pickle.load(f)
        with open(merges_filepath,"rb") as f:
            merges = pickle.load(f)
        return cls(vocab,merges,special_tokens)

    def decode(self, ids:list[int]):
        if not ids:
            return ""
        byte_list = []
        for ID in ids:
            byte_list.append(self.vocab[ID])
        tokens = b"".join(byte_list)
        return tokens.decode("utf-8",errors="replace")

    def encode(self, text:str) -> list[int]:
        # 构建分割特殊标记的正则,要保留特殊标记，不能丢掉
        if self.special_tokens:
            # 按字符串长度从长到短排序，要确保先匹配长标记
            sorted_special_tokens = sorted(self.special_tokens,key=len,reverse=True)
            # 使用捕获组 () 保留分割出的特殊标记
            split_pattern = "(" + "|".join(re.escape(tok) for tok in sorted_special_tokens) + ")"
            # 按特殊标记进行分割
            text_segment = re.split(split_pattern, text)
        else:
            text_segment = [text]
        
        ids = []
        for segment in text_segment:
            if not segment:
                continue

            # 如果当前是一个特殊标记，直接转为对应的字节ID
            if self.special_tokens and segment in self.special_tokens:
                b_token = segment.encode("utf-8")
                ids.append(self.byte_to_id[b_token])
                continue

            # 普通文本，正则划分
            matches = re.finditer(PAT, segment)
            for match in matches:
                word_b = match.group(0).encode("utf-8")
                # 将 bytes 拆成单个字节（tuple 形式），例如 b'hello' -> (b'h', b'e', b'l', b'l', b'o')
                # 注意：处理多字节 UTF-8 字符（如中文）时，需要按字节拆分，而不是按字符
                byte_tuple = tuple(bytes([b]) for b in word_b)

                # 应用bpe合并
                ids.extend(self.apply_bpe(byte_tuple))

        return ids

    def apply_bpe(self, byte_tuple: tuple[bytes]) -> list[int]:
        """对单个预分词片段应用 BPE 合并规则，并返回对应的 ID 列表"""
        # 如果词表里直接有这个完整的 bytes，直接返回
        word = list(byte_tuple)
        if len(word) < 2:
            return [self.byte_to_id[word[0]]]
        
        while len(word) > 1 :
            # 找出当前相邻对中，在merge_rank中优先级最高的一对(rank最小)
            pairs = [(word[i],word[i+1]) for i in range(len(word)-1)]
            # 找出可以合并的pair
            valid_pairs = [p for p in pairs if p in self.merge_ranks]
            if not valid_pairs:
                break

            # 找到优先级最高的合并对
            best_pair = min(valid_pairs, key=lambda p: self.merge_ranks[p])
            # 合并
            new_word = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == best_pair[0] and word[i+1] == best_pair[1]:
                    new_word.append(word[i] + word[i+1])
                    i+=2
                else:
                    new_word.append(word[i])
                    i+=1
            word = new_word

        # 返回对应的ID
        return [self.byte_to_id[p] for p in word]

    def encode_iterable(self, iterable):
        """
        接收字符串的可迭代对象（如文件对象），逐段进行编码并逐个产出 token ID。
        这是一种流式处理方式，避免将大文件一次性加载到内存中。
        yield 是生成器（Generator）的核心关键字。你可以把它理解为一个“会暂停并记住进度的 return”
        """
        for chunk in iterable:
            ids = self.encode(chunk)
            # 逐个yield产出的ID
            for token_id in ids:
                yield token_id

"""以下均为测试"""

def calculate_compression(docs, tokenizer, dataset_name):
    print(f"--- {dataset_name} 压缩率统计 ---")
    total_bytes = 0
    total_tokens = 0
    
    for i, doc in enumerate(docs):
        # 1. 计算原始 UTF-8 字节数
        raw_bytes = len(doc.encode("utf-8"))
        
        # 2. 计算 encode 后的 token 数
        token_ids = tokenizer.encode(doc)
        num_tokens = len(token_ids)
        
        total_bytes += raw_bytes
        total_tokens += num_tokens
        
        # 打印单篇文档的压缩率
        # print(f"文档 {i+1}: 字节数={raw_bytes}, token数={num_tokens}, 压缩率={raw_bytes/num_tokens:.2f}")
    
    # 计算平均压缩率 (这里用总字节数 / 总 token 数更科学，避免单篇极值影响)
    avg_compression = total_bytes / total_tokens if total_tokens > 0 else 0
    print(f"总计: 原始字节数={total_bytes}, Token数={total_tokens}")
    print(f"{dataset_name} 平均压缩率: {avg_compression:.2f} bytes/token\n")
    return avg_compression

def measure_throughput(text, tokenizer, description):
    # 1. 计算原始 UTF-8 字节数
    byte_count = len(text.encode("utf-8"))
    
    # 2. 记录开始时间
    start_time = time.perf_counter()
    
    # 3. 执行编码
    tokens = tokenizer.encode(text)
    
    # 4. 记录结束时间
    end_time = time.perf_counter()
    
    # 5. 计算耗时和吞吐量
    elapsed_time = end_time - start_time
    token_count = len(tokens)

    throughput = byte_count / elapsed_time
    
    print(f"--- {description} ---")
    print(f"原始文本大小: {byte_count / 1024:.2f} KB")
    print(f"生成 Token 数: {token_count}")
    print(f"编码耗时: {elapsed_time:.4f} 秒")
    print(f"吞吐量: {throughput / 1024:.2f} KB/s 或 {throughput:.2f} Bytes/s\n")
    
    return throughput

def tokenize_and_save_uint16(input_path, output_path, tokenizer):
    print(f"开始处理: {input_path} -> {output_path} ...")
    if not os.path.exists(input_path):
        print(f"文件不存在，跳过: {input_path}")
        return

    with open(input_path, "r", encoding="utf-8") as f:
        # 使用 np.fromiter 直接消费生成器，指定 dtype 为 uint16
        # 注意：np.fromiter 会一次性在内存中构建完整数组。
        # 如果文件极大（比如超过可用内存），建议分块写入，见下方补充说明。
        token_array = np.fromiter(
            tokenizer.encode_iterable(f), 
            dtype=np.uint16
        )

    # 保存为 .npy 格式（推荐，包含 shape 和 dtype 元数据，加载极快）
    np.save(output_path, token_array)
    
    # 查看文件大小
    file_size_mb = os.path.getsize(f"{output_path}.npy") / 1024 / 1024
    print(f"处理完成！共 {len(token_array)} 个 token，文件大小: {file_size_mb:.2f} MB\n")

# 测试
if __name__ == "__main__":
    owt_tokenizer = Tokenizer.from_files(
        vocab_filepath="./data/owt_vocab.pkl", 
        merges_filepath="./data/owt_merges.pkl",
        special_tokens=["<|endoftext|>"])
    tiny_tokenizer = Tokenizer.from_files(
        vocab_filepath="data/tiny_vocab.pkl",
        merges_filepath="data/tiny_merges.pkl",
        special_tokens=["<|endoftext|>"]
    )

    # # 读取Tiny数据集
    # with open("data/TinyStoriesV2-GPT4-valid.txt", "r", encoding="utf-8") as f:
    #     tiny_text = f.read()

    # # 按特殊标记分割，并取前10个文档
    # tiny_docs = tiny_text.split("<|endoftext|>")
    # tiny_10_docs = [doc for doc in tiny_docs if doc.strip()][:10]

    # print(f"成功提取了 {len(tiny_10_docs)} 个 Tiny 文档。")

    # # 为了高效提取owt 10 篇文档，我们可以流式按行读取
    # owt_10_docs = []
    # current_doc = []
    # with open("data/owt_valid.txt","r",encoding="utf-8") as f:
    #     for line in f:
    #         if "<|endoftext|>" in line:
    #             parts = line.split("<|endoftext|>")
    #             current_doc.append(parts[0])

    #             # 第一部分拼接到当前文档，完成一篇
    #             owt_10_docs.append("".join(current_doc))
    #             current_doc = [] # 清空，准备下一篇

    #             # 如果这行特殊标记之后还有内容，那是下一篇的开头
    #             if len(parts) > 1 and parts[1]:
    #                 current_doc.append(parts[1])

    #             if len(owt_10_docs) >= 10:
    #                 break
    #         else:
    #             current_doc.append(line)
    # owt_10_docs = owt_10_docs[:10]
    # print(f"成功提取了 {len(owt_10_docs)} 个 OpenWebText 文档。")

    """分别计算各自的平均压缩率"""
    # tiny_ratio = calculate_compression(tiny_10_docs, tiny_tokenizer, "TinyStories")
    # owt_ratio = calculate_compression(owt_10_docs, owt_tokenizer, "OpenWebText")

    """交叉测试：用 TinyStories tokenizer 编码 OpenWebText 文档,压缩率会降低"""
    # owt_cross_ratio = calculate_compression(owt_10_docs, tiny_tokenizer, "OpenWebText")

    """测试Tokenizer的吞吐量"""
    # # 构造一个较大的文本块（例如：把提取出的 10 篇 OWT 文档拼起来）
    # large_owt_text = "<|endoftext|>".join(owt_10_docs)

    # # 构造 TinyStories 的测试文本
    # large_tiny_text = "<|endoftext|>".join(tiny_10_docs)

    # # --- 执行测试 ---
    # measure_throughput(large_tiny_text, tiny_tokenizer, "TinyStories Tokenizer 吞吐量")
    # measure_throughput(large_owt_text, owt_tokenizer, "OpenWebText Tokenizer 吞吐量")
        
    """编码完整数据集，这里只编码owt的验证集和tiny的训练和编码集"""
    tokenize_and_save_uint16("data/TinyStoriesV2-GPT4-train.txt", "data/tiny_train_np", tiny_tokenizer)
    tokenize_and_save_uint16("data/TinyStoriesV2-GPT4-valid.txt", "data/tiny_valid_np", tiny_tokenizer)

    tokenize_and_save_uint16("data/owt_valid.txt", "data/owt_valid_np", owt_tokenizer)