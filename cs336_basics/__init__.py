import importlib.metadata
import regex as re

def tran_tuple(test1): #按字节分开word
    test1_encoded = test1.encode("utf-8")
    test1_encoded_tuple = ()
     
    for i in range(len(test1_encoded)):
        test1_encoded_tuple += (test1_encoded[i:i+1],)
    return test1_encoded_tuple

def byte_pair_freq(tuple_list): # 统计每个相邻字节对的频次
    bytes_freq = {}
    for byte_tuple,num in tuple_list.items():
        pair_list = {}
        for i in range(len(byte_tuple)-1):
            pair = byte_tuple[i:i+2]
            if pair in pair_list:
                pair_list[pair] += 1
            else:
                pair_list[pair] = 1
        for pair,n in pair_list.items():
            if pair in bytes_freq:
                bytes_freq[pair] += n * num
            else:
                bytes_freq[pair] = n * num
    return bytes_freq

def bpe_example(test):
    words = test.split()
    word_list = {} # 存每个word的频次
    tuple_list = {} # 存每个word按字节分开的元组的频次
    pair_list = [] # 保存每一轮合并的符号对

    # 统计每个单词的频次
    for word in words:
        if word in word_list:
            word_list[word] += 1
        else:
            word_list[word] = 1
    # 把单词按每个字节分开成元组的频次
    for word,num in word_list.items():
        tuple_list[tran_tuple(word)] = num
    
    n = 6
    while(n):
        bytes_freq = {} # 存每个字节对的频次
        merge_tuple = {} # 存每次合并后的字节元组
        bytes_freq = byte_pair_freq(tuple_list)
        if not bytes_freq:
            break
        # 按频率最大，且频率相同时，按字节对（元组）字典序最大（标准 BPE 规则）
        max_pair,max_freq = max(bytes_freq.items(),key = lambda x:(x[1],x[0]))
        pair_list.append(max_pair)
        if max_freq == 1:
            break
        # 合并两个字节
        max_byte = max_pair[0] + max_pair[1]
        # 遍历元组列表
        for word_b,num in tuple_list.items():
            i = 0
            new_tuple = ()
            while i < len(word_b):
                # print(word_b[i],max_byte[0])
                # exit()
                if i < len(word_b)-1 and word_b[i] == max_pair[0] and word_b[i+1] == max_pair[1]:
                    new_tuple += (max_byte,)
                    i += 2
                else:
                    new_tuple += (word_b[i],)
                    i += 1
            merge_tuple[new_tuple] = merge_tuple.get(new_tuple,0) + num
        tuple_list = merge_tuple
        n -= 1

    return tuple_list,pair_list


# PAT =  r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
try:
    # __version__ = importlib.metadata.version("cs336_basics")
    # 获取预词元
    # matches = re.finditer(PAT,"some text that i'll pre-tokenize")
    # # 提取字符串并转为字节
    # pre_tokens_bytes = []

    # for match in matches:
    #     chunk_str = match.group(0) #提取出字符串
    #     chunk_bytes = chunk_str.encode("utf-8")
    #     pre_tokens_bytes.append(chunk_bytes)

    # print(pre_tokens_bytes)
    test = """low low low low low lower lower widest widest widest newest newest newest newest newest newest"""
    print(bpe_example(test))
    
except importlib.metadata.PackageNotFoundError:
    pass
