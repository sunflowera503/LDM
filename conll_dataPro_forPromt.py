import json

def allSentence(dataPath):
    keys = ["0_0", "1_1", "2_2", "3_3"]
    result_dict = {}
    result_dict_type={}
    i = 0
    for dataItem in dataPath:
        sentenceNum = 0
        train_str = ''
        train_label=''
        with open(dataItem) as f:
            for line in f:
                line = line.strip()
                if line:
                    word, label = line.split()
                    # 获得word和label后，如何重新组合成一个新文件
                    train_str = train_str + word + ' '
                    train_label = train_label + label + ' '
                else:
                    train_str = train_str.strip()
                    train_label = train_label.strip()
                    train_str = train_str + '\n'
                    train_label = train_label +'\n'
                    sentenceNum += 1

        result_dict[keys[i]] = train_str
        result_dict_type[keys[i]] = train_label
        i += 1
    data = {"dict":result_dict,"type":result_dict_type}
    save_file="./data/conll2003/alltrain.json"
    # 打开或创建一个名为"output.txt"的文件，并以写入模式('w')打开
    with open(save_file, "w") as file:
        # 将字符串写入文件
        json.dump(data, file)



def allTestSentence(testdataPath):
    result_dict = {}
    result_dict_type = {}
    i = 0
    for dataItem in testdataPath:
        sentenceNum = 0
        train_str = ''
        train_label = ''
        with open(dataItem) as f:
            for line in f:
                line = line.strip()
                if line:
                    word, label = line.split()
                    # 获得word和label后，如何重新组合成一个新文件
                    train_str = train_str + word + ' '
                    train_label = train_label + label + ' '
                else:
                    train_str = train_str.strip()
                    train_label = train_label.strip()
                    train_str = train_str + '\n'
                    train_label = train_label + '\n'
                    sentenceNum += 1

        result_dict[i] = train_str
        result_dict_type[i] = train_label
        i += 1
    data = {"dict": result_dict, "type": result_dict_type}
    save_file = "./data/conll2003/alltest.json"
    # 打开或创建一个名为"output.txt"的文件，并以写入模式('w')打开
    with open(save_file, "w") as file:
        # 将字符串写入文件
        json.dump(data, file)

if __name__ == '__main__':
    dataPath = ['./data/conll2003/trainPro.txt',
                './data/conll2003/conll-5-shot-0.txt',
                './data/conll2003/conll-5-shot-1.txt',
                './data/conll2003/conll-5-shot-2.txt']
    allSentence(dataPath)
    testdataPath = ['./data/conll2003/testPro.txt']
    allTestSentence(testdataPath)
