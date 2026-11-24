import importlib.metadata
import regex as re
import time
from .pretokenization_example import find_chunk_boundaries
import os
import multiprocessing

PAT =  r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

# 初始化词表
def vocab_init(special_tokens):
    vocab = {}
    i = 0
    for special_token in special_tokens:
        vocab[i] = special_token.encode("utf-8")
        i += 1
    for j in range(256):
        vocab[i] = bytes([j])
        i += 1
    return vocab


# def process_chunk_worker(input_path, start_byte, end_byte, special_tokens):
#     # 二进制方式打开文件，并seek到指定位置
#     with open(input_path, "rb") as f:
#         f.seek(start_byte)
#         # 读取指定的字节数
#         chunk_bytes = f.read(end_byte - start_byte)

#     # 解码为UTF-8字符串
#     chunk_text = chunk_bytes.decode("utf-8", errors="ignore")

#     # 调用process_chunk
#     word_counts = process_chunk(chunk_text, special_tokens)

#     return word_counts

# def process_chunk_worker(input_path, start_byte, end_byte, special_tokens):
#     word_counts = {}
    
#     # 1. 用二进制模式打开文件，并 seek 到起始位置
#     with open(input_path, "rb") as f:
#         f.seek(start_byte)
        
#         # 2. 逐行读取，直到读满这个块的范围
#         while f.tell() < end_byte:
#             line = f.readline() # 一次只读一行
#             if not line:        # 如果读到了文件末尾
#                 break
                
#             # 3. 逐行解码
#             line_text = line.decode("utf-8", errors="ignore")
            
#             # 4. 对这一行进行 process_chunk 处理
#             # 为了兼容你的 process_chunk，这里把它当做一个包含一行的列表/文本传进去
#             # 假设你的 process_chunk 返回一个 dict，我们就合并到 word_counts 里
#             line_counts = process_chunk(line_text, special_tokens)
#             for word, count in line_counts.items():
#                 word_counts[word] = word_counts.get(word, 0) + count
                
#     return word_counts

def process_chunk_worker(input_path, start_byte, end_byte, special_tokens):
    # 1. 用二进制模式打开文件，并 seek 到起始位置
    with open(input_path, "rb") as f:
        f.seek(start_byte)
        
        # 2. 一次性读取这个块的所有字节
        chunk_bytes = f.read(end_byte - start_byte)
        
    # 3. 解码为字符串
    chunk_text = chunk_bytes.decode("utf-8", errors="ignore")
    
    # 4. 直接调用 process_chunk 返回频次字典，主进程负责合并
    return process_chunk(chunk_text, special_tokens)

def process_chunk(chunk_text, special_tokens):
    # 构建分割特殊标记的正则
    # 比如special_tokens = ['<|endoftext|>']
    if special_tokens:
        # re.escape就是为了防止特殊字符（比如|）影响正则语法
        split_pattern = "|".join(re.escape(tok) for tok in special_tokens)

        # 按照特殊标记进行分割，一段一段的分割完
        text_segments = re.split(split_pattern, chunk_text)
    else:
        text_segments = [chunk_text] # 转为列表

    word_counts = {} # 存每个word的频次
    for segment in text_segments:
        # 按正则表达式分词
        words = re.finditer(PAT,segment)
        # 统计每个单词的频次
        for word in words:
            if word.group(0) in word_counts:
                word_counts[word.group(0)] += 1
            else:
                word_counts[word.group(0)] = 1

    return word_counts

def tran_tuple(test1): #按字节分开word
    test1_encoded = test1.encode("utf-8")
    test1_encoded_tuple = ()
     
    for i in range(len(test1_encoded)):
        test1_encoded_tuple += (test1_encoded[i:i+1],)
    return test1_encoded_tuple

def byte_pair_freq(tuple_list): # 统计每个相邻字节对的频次和片段索引
    bytes_freq = {}
    bytes_tuple = {} # 片段索引，哪些片段包含该符号对
    for byte_tuple,num in tuple_list.items():
        pair_list = {}
        for i in range(len(byte_tuple)-1):
            pair = byte_tuple[i:i+2]
            # 如果键存在就直接add，如果不存在，先set（），再add
            bytes_tuple.setdefault(pair,set()).add(byte_tuple)
            if pair in pair_list:
                pair_list[pair] += 1
            else:
                pair_list[pair] = 1
        for pair,n in pair_list.items():
            if pair in bytes_freq:
                bytes_freq[pair] += n * num
            else:
                bytes_freq[pair] = n * num
    return bytes_freq,bytes_tuple

def merge_word(word_b, max_pair, max_byte):
    """
    专门把单词中的max_pair替换为max_byte
    """
    i = 0
    new_list = []
    while i < len(word_b):
        # print(word_b[i],max_byte[0])
        # exit()
        if i < len(word_b)-1 and word_b[i] == max_pair[0] and word_b[i+1] == max_pair[1]:
            new_list.append(max_byte)
            i += 2
        else:
            new_list.append(word_b[i])
            i += 1
    return tuple(new_list)


def train_bpe(input_path, vocab_size, special_tokens):
    # 检查边界条件
    if vocab_size < 256 + len(special_tokens):
        raise ValueError(f"vocab_size 必须 >= {256 + len(special_tokens)}")
   
    # 调用辅助函数获取边界
    num_processes = multiprocessing.cpu_count()
    num_chunks = num_processes * 4

    # 获取边界字节位置
    with open(input_path, "rb") as f:
        boundaries = find_chunk_boundaries(f, num_chunks, b"<|endoftext|>")

    # 构建任务参数列表
    tasks = []
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        tasks.append((input_path, start, end, special_tokens))
    # 启动多进程池
    print(f"开始多进程预分词，共分为 {len(tasks)} 个块...")

    total_word_counts = {}
    with multiprocessing.Pool(processes= num_processes) as pool:
        # 使用starmap 来传递多个参数
        results = pool.starmap(process_chunk_worker, tasks)

    # 主进程汇总
    for word_counts in results:
        for word, count in word_counts.items():
            total_word_counts[word] = total_word_counts.get(word,0) + count
    print(f"预分词完成，共统计到 {len(total_word_counts)} 个独立单词。")

    # # 读取文件
    # with open(input_path, "r" ,encoding="utf-8") as f:
    #     text = f.read()
    
    # 初始化词表
    vocab = vocab_init(special_tokens)
    # 预分词+统计单词词频
    # word_counts = process_chunk(text, special_tokens)
    tuple_list = {} # 存每个word按字节分开的元组的频次
    pair_list = [] # 保存每一轮合并的符号对

    # 把单词按每个字节分开成元组的频次
    for word,num in total_word_counts.items():
        tuple_list[tran_tuple(word)] = num

    bytes_freq = {} # 存每个字节对的频次
    bytes_tuple = {} # 片段索引，哪些片段包含该符号对
    bytes_freq,bytes_tuple = byte_pair_freq(tuple_list)
    num_merge = vocab_size - 256 - len(special_tokens)
    for _ in range(num_merge):
        if not bytes_freq:
            break
        # 按频率最大，且频率相同时，按字节对（元组）字典序最大（标准 BPE 规则）
        max_pair,max_freq = max(bytes_freq.items(),key = lambda x:(x[1],x[0]))
        
        # 合并两个字节
        max_byte = max_pair[0] + max_pair[1]
        # 取出需要合并符号对的单词
        affected_words = bytes_tuple.get(max_pair, set()).copy()
        if not affected_words:
            break
        # 把新字符加入词表
        vocab[len(vocab)] = max_byte
        # 记录合并顺序
        pair_list.append(max_pair)

        for affected_word in affected_words:
            for i in range(len(affected_word)-1):
                pair = affected_word[i:i+2]
                # 撤销旧片段对频次的贡献
                bytes_freq[pair] -= tuple_list[affected_word]
                # 从原索引中移除旧片段
                bytes_tuple[pair].discard(affected_word)
                # 当没有任何片段包含这个符号对时，撤销条目
                if bytes_freq[pair] == 0:
                    del bytes_tuple[pair]
                    del bytes_freq[pair]
        # for pair,byte_tuple in list(bytes_tuple.items()):
        #     # 遍历副本，删除操作作用于原集合
        #     for word_b in byte_tuple.copy():
        #         if word_b in affected_words:
        #             # 统计这个符号对在旧片段中出现几次
        #             m = 0
        #             for i in range(len(word_b) - 1):
        #                 if word_b[i:i+2] == pair:
        #                     m += 1
        #             # 撤销旧片段对频次的贡献
        #             bytes_freq[pair] -= m * tuple_list[word_b]
        #             # 从原索引中移除旧片段
        #             byte_tuple.discard(word_b)

        #     # 没有任何片段包含这个符号对时，撤销条目
        #     if not byte_tuple:
        #         del bytes_tuple[pair]
        #         del bytes_freq[pair]
                
        # 遍历元组列表
        for word_b in affected_words:
            # 拿到该词的频次
            num = tuple_list[word_b]
            # 拿到字节对合并之后的单词
            new_word_b = merge_word(word_b, max_pair, max_byte)
            # 保存新片段的频次
            tuple_list[new_word_b] = tuple_list.get(new_word_b,0) + num
            # 添加新片段对频次表和索引表的贡献
            for i in range(len(new_word_b)-1):
                pair = new_word_b[i:i+2]
                # 更新频次表
                bytes_freq[pair] = bytes_freq.get(pair,0) + num
                # 更新索引表
                bytes_tuple.setdefault(pair, set()).add(new_word_b)
            # 删除旧值
            del tuple_list[word_b]
    
    return vocab,pair_list

