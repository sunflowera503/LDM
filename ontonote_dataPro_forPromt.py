import json

def allSentence(dataPath):
    keys = ["0_0", "1_1", "2_2", "3_3","4_4", "5_5"]
    result_dict = {}
    result_dict_type={}
    i = 0
    for dataItem in dataPath:
        sentenceNum = 0
        train_str = ''
        train_label=''
        #with open(devPath, 'r', encoding='utf-8') as f:
        with open(dataItem, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    word, label = line.split()

                    train_str = train_str + word + ' '
                    train_label = train_label + label + ' '
                else:
                    if word != '':
                        train_str = train_str.strip()
                        train_label = train_label.strip()
                        train_str = train_str + '\n'
                        train_label = train_label + '\n'
                        sentenceNum += 1
                        word=''

        result_dict[keys[i]] = train_str
        result_dict_type[keys[i]] = train_label
        i += 1
    data = {"dict":result_dict,"type":result_dict_type}
    save_file="./data/OntoNote5/alltrain.json"
    with open(save_file, "w") as file:
        json.dump(data, file)



def allTestSentence(testdataPath):
    result_dict = {}
    result_dict_type = {}
    i = 0
    for dataItem in testdataPath:
        sentenceNum = 0
        train_str = ''
        train_label = ''
        with open(dataItem, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    word, label = line.split()

                    train_str = train_str + word + ' '
                    train_label = train_label + label + ' '
                else:
                    if word != '':
                        train_str = train_str.strip()
                        train_label = train_label.strip()
                        train_str = train_str + '\n'
                        train_label = train_label + '\n'
                        sentenceNum += 1
                        word=''

        result_dict[i] = train_str
        result_dict_type[i] = train_label
        i += 1
    data = {"dict": result_dict, "type": result_dict_type}
    save_file = "./data/OntoNote5/alltest.json"
    with open(save_file, "w") as file:
        json.dump(data, file)

if __name__ == '__main__':
    dataPath = ['./data/OntoNote5/train.txt',
                './data/OntoNote5/ontonote-5-shot-0.txt',
                './data/OntoNote5/ontonote-5-shot-1.txt',
                './data/OntoNote5/ontonote-5-shot-2.txt',
                './data/OntoNote5/ontonote-5-shot-3.txt',
                './data/OntoNote5/ontonote-5-shot-4.txt']
    allSentence(dataPath)
    testdataPath = ['./data/OntoNote5/test.txt']
    allTestSentence(testdataPath)
