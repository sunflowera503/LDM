import copy
import json
import random
from sympy import false

from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoTokenizer

from collections import OrderedDict
from copy import deepcopy

import nltk
from nltk.corpus import wordnet
import torch
from sklearn.metrics.pairwise import cosine_similarity

from util import get_mixed_data

nltk.data.path.append('/mnt/sda2/../nltk_data')



class BaseInputReader(object):
    def __init__(self, config: dict,splited_train_data,splited_test_data,permutationNum,id2type,entity_dict,label_word_dict):
        #types = json.load(open(types_path), object_pairs_hook=OrderedDict)
        self.id2type = id2type
        self.learned_types = [0]
        self.prev_learned_types = [0]
        self.permutationNum = permutationNum
        self.splited_train_data = splited_train_data
        self.splited_test_data = splited_test_data
        self.current_all_train_data = []
        self.entity_dict = entity_dict
        self.label_word_dict = label_word_dict

        self._config = config

        keys = list(self.splited_train_data.keys())

        self.shuffled_keys=keys
        self.all_seen_type_list=[]
        self.all_seen_type=[]
        self.iterNum = 0

    def __iter__(self):
        return self
    def __next__(self):

        self.len = len(self.splited_train_data)
        if self.iterNum  == self.len:
            raise StopIteration()
        index = self.shuffled_keys[self.iterNum]
        training_data = deepcopy(self.splited_train_data[index])

        test_data = deepcopy(self.splited_test_data['0'])
        org_test_data = deepcopy(self.splited_test_data['0'])


        current_learned_type = self.id2type[self.iterNum]
        for item in self.id2type[self.iterNum]:
            if not item in self.learned_types:
                self.learned_types.append(item)

        types_list = training_data[1]
        for sub_type_list in types_list:
            typelen = len(sub_type_list)
            for index in range(typelen):
                element = sub_type_list[index]
                if element not in current_learned_type and element != 0:
                    sub_type_list[index] = 0
        self.current_all_train_data.append(training_data)

        for ttype_list in test_data[1]:
            tvalid_length = len(ttype_list)

            for tindex in range(tvalid_length):
                telement = ttype_list[tindex]
                if telement not in self.learned_types and telement != 0:
                    ttype_list[tindex] = 0


        self.iterNum += 1

        return training_data,self.current_all_train_data,test_data,org_test_data,current_learned_type,self.learned_types,self.entity_dict,self.label_word_dict

class InputReader(BaseInputReader):
    def __init__(self, config: dict, tokenizer: AutoTokenizer,label2idx,streams_indexed,permutation):

        self._config = config
        self._tokenizer = tokenizer
        self._vocabulary_size = tokenizer.vocab_size
        self._context_size = -1
        self.max_length = 128
        self.permutationNum = permutation
        self.prompt_length = config['prompt_length']
        self.prompt_type = config['prompt_type']

        self.word_map = config['word_map']
        self.word2class = OrderedDict()
        for key, value in self.word_map.items():
            self.word2class[value] = key


        self.train_data_paths = config['train_file']
        self.test_data_path = config['test_file']
        self.batch = 0



        self.id2type = streams_indexed
        self.label2idx=label2idx

        self.entity_dict={}
        self.label_word_dict={}

        self.splited_train_data = self.read(self.train_data_paths,streams_indexed)
        self.splited_test_data = self.read(self.test_data_path,streams_indexed)




    def read(self,train_data_paths,streams_indexed):

        split_data={}
        split_data_type={}
        documents = json.load(open(train_data_paths))
        data = documents.get('dict',{})
        type = documents.get('type',{})
        for documentId,document in tqdm(data.items(),desc="Parse dataset"):

            if documentId=='0_0':
                self.build_entity_dict(documentId,document,type[documentId],self.label2idx)
                self.build_label_word_dict(documentId,document,type[documentId],self.label2idx)
            tokens, labels, masks, spans = self._collect_dataset(documentId,document,type[documentId],self.label2idx)

            is_len = self.check_sublist_lengths_zip(labels, spans)
            split_data[documentId] = [tokens, labels, masks, spans]

            data = self._tokenizer
        return split_data


    def build_entity_dict(self,documentId,document,typelist,label2id):
        entity_dict={}
        Sentence_typelist = []
        all_type_list = typelist.split('\n')
        for item in all_type_list:
            if item != '':
                eachSentence_typelist = item.split()
                Sentence_typelist.append(eachSentence_typelist)
        sentences = document.split('\n')

        for index in range(len(sentences)):
            if sentences[index] != '':
                sentence = sentences[index]
                sent = sentence.split()
                lab = Sentence_typelist[index]

                current_entity = ""
                entity_type = ""
                for word, tag in zip(sent, lab):
                    if tag.startswith('B-'):
                        if current_entity:
                            if entity_type not in entity_dict:
                                entity_dict[entity_type] = set()
                            entity_dict[entity_type].add(current_entity)
                        current_entity = word
                        entity_type = tag.split('-')[1]
                    elif tag.startswith('I-'):
                        current_entity += " " + word
                    else:
                        if current_entity:
                            if entity_type not in entity_dict:
                                entity_dict[entity_type] = set()
                            entity_dict[entity_type].add(current_entity)
                        current_entity = ""
                        entity_type = ""
                if current_entity:
                    if entity_type not in entity_dict:
                        entity_dict[entity_type] = set()
                    entity_dict[entity_type].add(current_entity)

        self.entity_dict = entity_dict

    def build_label_word_dict(self, documentId, document, typelist, label2id):
        label_word_dict = {}
        Sentence_typelist = []
        all_type_list = typelist.split('\n')
        for item in all_type_list:
            if item != '':
                eachSentence_typelist = item.split()
                Sentence_typelist.append(eachSentence_typelist)

        sentences = document.split('\n')

        for index in range(len(sentences)):
            if sentences[index] != '':
                sentence = sentences[index]
                sent = sentence.split()
                lab = Sentence_typelist[index]

                for word, tag in zip(sent, lab):
                    if tag not in label_word_dict:
                        label_word_dict[tag] = set()
                    label_word_dict[tag].add(word)

        self.label_word_dict = label_word_dict




    def get_distribution(self,truelabel_list, label_list, count=True):
        label_distribution = dict()
        count_tok_test = 0
        for y_list in truelabel_list:
            for y in y_list:
                if y != -1:
                    label_name = label_list[y]
                    if "B-" in label_name or "S-" in label_name:
                        count_tok_test += 1
                        label_name = label_name.split("-")[1]
                        if label_name not in label_distribution:
                            label_distribution[label_name] = 1
                        else:
                            label_distribution[label_name] += 1

        if count:
            return label_distribution
        else:
            for key in label_distribution:
                freq = label_distribution[key] / count_tok_test
                label_distribution[key] = round(freq, 2)
            return label_distribution

    def _collect_dataset(self,documentId,document,typelist,label2id):

        special_tokens_map = self._tokenizer.special_tokens_map
        doc_encoding = [self._tokenizer.convert_tokens_to_ids(special_tokens_map['cls_token'])]

        Sentence_typelist=[]
        all_type_list = typelist.split('\n')
        for item in all_type_list:
            if item != '':
                eachSentence_typelist = item.split()
                Sentence_typelist.append(eachSentence_typelist)


        type2id_list=[]
        for sublist in Sentence_typelist:
            subtype2id =[]
            for label in sublist:
                if label=='O':
                    subtype2id.append(0)
                elif label not in label2id.keys():
                    subtype2id.append(0)
                else:
                    subtype2id.append(label2id[label])
            type2id_list.append(subtype2id)
        sentences = document.split('\n')
        sentenceLen = len(sentences)
        last_sent = sentences[sentenceLen-1]

        word_spans = []
        input_labels = []
        for stindex in range(sentenceLen):
            sentence = sentences[stindex].strip()
            if sentence != '':

                stlabel = type2id_list[stindex]

                sentence = sentence.lower()
                words = sentence.split(" ")
                current_token_index = 1
                current_sentence_words_span = []
                current_input_label = []
                if len(stlabel) != len(words):
                    print(f"label and words of the {stindex} sentence not equal")


                for wlindex in range(len(stlabel)):
                    if wlindex < self.max_length:
                        word = words[wlindex]
                        thislabel = stlabel[wlindex]
                        word_tokens = self._tokenizer.tokenize(word)
                        start_index = current_token_index
                        current_token_index += len(word_tokens)
                        end_index = current_token_index - 1


                        if start_index < self.max_length - 2 and end_index >= self.max_length-1:
                            end_index = self.max_length - 2

                            current_sentence_words_span.append([start_index, end_index])
                            current_input_label.append(thislabel)
                            break

                        if start_index < self.max_length-1 and end_index < self.max_length-1:
                            current_sentence_words_span.append((start_index, end_index))
                            current_input_label.append(thislabel)
                        else:

                            break
                    else:
                        break

                word_spans.append(current_sentence_words_span)
                input_labels.append(current_input_label)

        promptSentences = []

        if self.prompt_length > 0:

            if self.prompt_type == "onlylabel":
                for index in range(sentenceLen):
                    sentence = sentences[index]
                    sentence = sentence.lower()
                    truelabel = all_type_list[index]
                    if sentence != '' and truelabel != '':
                        # 构建label
                        truelabel = truelabel.strip()
                        tags = truelabel.split(" ")
                        normalized_tags = []
                        classWords = ''
                        for tag in tags:
                            if tag.startswith('B-') or tag.startswith('I-'):
                                if tag in label2id.keys():
                                    classWords = self.word_map[tag[2:]]
                                else:
                                    continue
                            elif tag == 'O':
                                classWords = self.word_map['O']
                            normalized_tags.append(classWords)
                        tag_class = list(set(normalized_tags))
                        labelPrompt = " ".join(tag_class)
                        promptSentence = '[CLS] ' + sentence + ' [SEP]' + ' ' + labelPrompt
                        promptSentences.append(promptSentence)
            elif self.prompt_type == "nolabel":
                for index in range(sentenceLen):
                    sentence = sentences[index]
                    sentence = sentence.lower()
                    truelabel = all_type_list[index]
                    if sentence != '' and truelabel != '':
                        truelabel = truelabel.strip()
                        tags = truelabel.split(" ")
                        normalized_tags = []
                        classWords = ''
                        for tag in tags:
                            if tag.startswith('B-') or tag.startswith('I-'):
                                if tag in label2id.keys():
                                    classWords = self.word_map[tag[2:]]
                                else:
                                    continue
                            elif tag == 'O':
                                classWords = self.word_map['O']
                            normalized_tags.append(classWords)
                        tag_class = list(set(normalized_tags))
                        labelPrompt = " ".join(tag_class)

                        promptSentence = '[CLS] ' + sentence + ' [SEP]'
                        promptSentences.append(promptSentence)

        else:
            prompt = []



        i=0
        data_tokens, data_labels, data_masks, data_spans = [], [], [], []
        for docId in range(len(promptSentences)):
            promptText=promptSentences[docId]

            tokenized_text = self._tokenizer.tokenize(promptText)
            tokenized_input = self._tokenizer.convert_tokens_to_ids(tokenized_text)

            sep_token_id = self._tokenizer.sep_token_id
            sep_index = None
            for i, token_id in enumerate(tokenized_input):
                if token_id == sep_token_id:
                    sep_index = i
                    break



            if len(tokenized_input) > self.max_length:
                if sep_index is not None and sep_index > self.max_length - 1:

                    exceed_count = sep_index - (self.max_length - 1)

                    new_tokenized_input = tokenized_input[:sep_index - exceed_count] + [sep_token_id]

                    tokenized_input = new_tokenized_input[:self.max_length]
                else:
                    tokenized_input = tokenized_input[:self.max_length]

            thislength = min(len(tokenized_input), self.max_length)

            newtokeninput = []
            for i in range(0, thislength):
                newtokeninput.append(tokenized_input[i])
            for i in range(thislength, self.max_length):
                newtokeninput.append(0)
            data_tokens.append(newtokeninput)
            cls_token_id = self._tokenizer.cls_token_id

            mask=[]
            for i in range(0, thislength):
                mask.append(1)
            for i in range(thislength, self.max_length):
                mask.append(0)
            data_masks.append(mask)

            data_labels.append(input_labels[docId])

            data_spans.append(word_spans[docId])


        return data_tokens, data_labels, data_masks, data_spans

    def check_sublist_lengths_zip(self,data_labels, data_spans):

            count=0
            for sublist1, sublist2 in zip(data_labels, data_spans):

                if len(sublist1) != len(sublist2):
                    count += 1
                    print(sublist1)
                    print(sublist2)
            return count

    def __iter__(self):
        return BaseInputReader(self._config,self.splited_train_data,self.splited_test_data,self.permutationNum,self.id2type,self.entity_dict,self.label_word_dict)


    def _transform_sentence(self,typeId,data):
        rawtext = data
        # print(rawtext)
        touse = "[CLS] " + data + " [SEP]"
        # print(touse)
        tokens = self._tokenizer.tokenize(touse)
        # print(tokens)
        tokens = self._tokenizer.convert_tokens_to_ids(tokens)

        length = min(len(tokens), self.max_length)
        if (len(tokens) > self.max_length):
            tokens = tokens[:self.max_length]
        newtokens = []
        for i in range(0, length):
            newtokens.append(tokens[i])
        for i in range(length, self.max_length):
            newtokens.append(0)

        mask = []
        for i in range(0, length):
            mask.append(1)
        for i in range(length, self.max_length):
            mask.append(0)

        new_type_list = []
        new_type_list = [-1] * (self.max_length-1)
        new_type_list.insert(0, typeId)

        mask_pos = []
        mask_pos = [-1] * (self.max_length - 1)
        mask_pos.insert(0, 0)

        typelabel = 0

        return new_type_list,newtokens,mask,mask_pos,typelabel




class data_set_bert_prompt(Dataset):
    def __init__(self, data):
        super(Dataset).__init__()
        #self.data = data
        self.tokens = data[0]
        self.labels = data[1]
        self.masks = data[2]
        self.spans = data[3]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return [self.tokens[idx], self.labels[idx], self.masks[idx], self.spans[idx]]
    def extend(self, tokens, labels, masks, spans):
        self.tokens.extend(tokens)
        self.labels.extend(labels)
        self.masks.extend(masks)
        self.spans.extend(spans)


def get_data_loader_bert_prompt(config, steps, data,batch_size,shuffle=True, drop_last=False, ):
    dataset = data_set_bert_prompt(data)

    data_loader = DataLoader(
        dataset = dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        pin_memory=True,
        collate_fn=lambda x:x,
        drop_last=drop_last)
    return data_loader
def collect_exemplar_dataset(dataset, label2idx, stage, stage_id, labels):
    data = data_set_bert_prompt(dataset)
    if stage == 1:
        batch_size = 32#
    else:
        batch_size = 4
    data_loader = DataLoader(
        dataset=data,
        batch_size=batch_size,
        shuffle=True,
        pin_memory=True,
        collate_fn=lambda x: x,
        drop_last=False)
    data_tokens, data_labels, data_masks, data_spans = [], [], [], []
    for label in labels:
        labelindex = label2idx[label]
        for idx,task_data in enumerate(tqdm(data_loader)):
            train_x, train_y, train_masks, train_span = zip(*task_data)
            for dt in range(len(train_y)):
                add_label = []
                add_span = []
                new_t = {}
                for i in range(len(train_y[dt])):
                    if train_y[dt][i] == labelindex:
                        add_label.append(train_y[dt][i])
                        #add_label.append(train_y[dt])
                        add_span.append(train_span[dt][i])
                        #add_span.append(train_span[dt])
                if len(add_label) != 0:
                    valid_span = add_span
                    valid_label = add_label
                    data_tokens.append(train_x[dt])
                    data_labels.append(valid_label)
                    data_masks.append(train_masks[dt])
                    data_spans.append(valid_span)

    exemplar_data = [data_tokens,data_labels,data_masks,data_spans]
    return exemplar_data

def get_word_embedding(word, model, tokenizer,config):

    inputs = tokenizer(word, return_tensors='pt')
    input_ids = inputs['input_ids'].squeeze().tolist()
    input_ids.extend([0] * (128 - len(input_ids)))
    count = sum(num != 0 for num in input_ids)
    new_mask = []
    for i in range(0, count):
        new_mask.append(1)
    for i in range(count, 128):
        new_mask.append(0)
    input_ids = torch.LongTensor(input_ids).to(config['device'])
    new_mask = torch.LongTensor(new_mask).to(config['device'])
    input_ids = input_ids.unsqueeze(0)
    new_mask = new_mask.unsqueeze(0)
    with torch.no_grad():
        outputs = model.forward_backbone(input_ids,new_mask)

    embedding = outputs[:, 0, :].cpu().numpy()
    return embedding


def get_synonyms(word):

    if isinstance(word, list):

        word = " ".join(word)
    synonyms = []
    for syn in wordnet.synsets(word):
        for lemma in syn.lemmas():
            synonyms.append(lemma.name())
    return list(set(synonyms))

def get_data_dict(training_data,type):
    train_x = training_data[0]
    train_y = training_data[1]
    train_masks = training_data[2]
    train_span = training_data[3]

    new_data_dict = {0: [], 1: []}
    for sentenceId in range(len(train_y)):
        data_labels = []
        data_spans = []
        data_tokens = []
        data_masks = []
        this_tokens = train_x[sentenceId]
        this_train_y = train_y[sentenceId]
        this_span = train_span[sentenceId]
        this_mask = train_masks[sentenceId]
        count = sum([num != 0 for num in this_train_y])
        non_zero_positions = [i for i, num in enumerate(this_train_y) if num != 0]
        for y_index in range(len(this_train_y)):
            if this_train_y[y_index] in type:
                data_labels.append(this_train_y)
                data_spans.append(this_span)
                data_masks.append(this_mask)
                break
        if len(data_labels) != 0:
            data_tokens.append(this_tokens)
            new_data_dict[1].append([data_tokens, data_labels, data_masks,data_spans])
        else:
            new_data_dict[0].append([this_tokens, this_train_y, this_mask,this_span])
    return new_data_dict


def synonym_replacement_pretrained(config,model,tokenizer,training_data,new_data_dict,type,similarity_threshold=0.80):

    similarity_threshold = float(similarity_threshold)
    train_x = training_data[0]
    train_y = training_data[1]
    train_masks = training_data[2]
    train_span = training_data[3]


    new_train_x=[]
    new_train_y=[]
    new_train_mask=[]
    new_train_span=[]
    augment_sentence_count = 0
    for data_tokens,data_labels,data_mask,data_spans in new_data_dict[1]:
        new_token_ids = data_tokens[0].copy()
        new_bio_tags = data_labels[0].copy()
        new_span = data_spans[0].copy()
        new_sen_spans=[]
        new_tags=[]

        for index in range(len(new_bio_tags)):

            this_tokens = new_token_ids
            this_label = new_bio_tags[index]
            this_span = new_span[index]
            if this_label not in type:
                new_tags.append(this_label)
                new_sen_spans.append(this_span)
            else:
                new_before_tags = new_tags.copy()
                new_before_spans = new_sen_spans.copy()

                new_tags.append(this_label)
                new_sen_spans.append(this_span)

                start = this_span[0]
                end = this_span[1]

                original_entity = tokenizer.decode(this_tokens[start:end+1])
                original_embedding = get_word_embedding(original_entity, model, tokenizer,config)

                original_word = tokenizer.convert_ids_to_tokens(this_tokens[start])

                synonyms = get_synonyms(original_word)
                if len(synonyms)!=0:
                    for synonym in synonyms:
                        synonym_embedding = get_word_embedding(synonym, model, tokenizer, config)
                        similarity = cosine_similarity(original_embedding, synonym_embedding)[0][0]
                        if synonym.lower() != original_word:
                            if similarity > similarity_threshold:
                                new_result_label = []
                                new_result_span = []
                                synonym_tokens = tokenizer.tokenize(synonym)
                                synonym_ids = tokenizer.convert_tokens_to_ids(synonym_tokens)

                                new_start = start
                                new_end = start + len(synonym_ids) - 1
                                after_temp_tokens = new_token_ids[end + 1:]
                                before_temp_tokens = new_token_ids[:start]

                                new_temp_tokens=[]
                                new_temp_tokens.extend(before_temp_tokens)
                                new_temp_tokens.extend(synonym_ids)
                                new_temp_tokens.extend(after_temp_tokens)

                                length = sum([num != 0 for num in new_temp_tokens])
                                length = min(length, 128)
                                if (length > 128):
                                    new_temp_tokens = new_temp_tokens[:128]
                                newtokens = []
                                for i in range(0, length):
                                    newtokens.append(new_temp_tokens[i])
                                for i in range(length, 128):
                                    newtokens.append(0)
                                new_train_x.append(newtokens)

                                mask = []
                                for i in range(0, length):
                                    mask.append(1)
                                for i in range(length, 128):
                                    mask.append(0)
                                new_train_mask.append(mask)

                                spans_temp = []
                                new_this_span = (new_start, new_end)
                                spans_temp.append(new_this_span)

                                if index < len(new_bio_tags)-1:
                                    if new_end >= new_span[index + 1][0]:

                                        for new_span_index in range(index + 1, len(new_span)):
                                            span = new_span[new_span_index]
                                            span = (span[0] + len(synonym_ids) - 1, span[1] + len(synonym_ids) - 1)
                                            spans_temp.append(span)
                                    else:
                                        for new_span_index in range(index + 1, len(new_span)):
                                            span = new_span[new_span_index]
                                            minusLen = new_span[index + 1][0] - new_end - 1
                                            span = (span[0] - minusLen, span[1] - minusLen)
                                            spans_temp.append(span)
                                new_result_span.extend(new_before_spans)
                                new_result_span.extend(spans_temp)
                                for i, (s, e) in enumerate(new_result_span):
                                    if s >= 128 or e >= 128:
                                        print(f"Warning: span {s, e} at index {i} exceeds sequence length.")

                                new_train_span.append(new_result_span)

                                labels_temp = []
                                original_start_tag = this_label

                                temp_right_labels = new_bio_tags[index + 1:]

                                if original_start_tag in [1, 3, 5, 7, 9, 11, 13, 15, 17, 19]:
                                    labels_temp.append(original_start_tag)

                                elif original_start_tag in [2, 4, 6, 8, 10, 12, 14, 16, 18, 20]:
                                    labels_temp.append(original_start_tag)


                                labels_temp.extend(temp_right_labels)
                                new_result_label.extend(new_before_tags)
                                new_result_label.extend(labels_temp)
                                new_train_y.append(new_result_label)

                                augment_sentence_count += 1

    new_train_data=[new_train_x,new_train_y,new_train_mask,new_train_span]
    return new_train_data

def find_patterns(lst,current_learned_type):
    result = []
    i = 0
    while i < len(lst):
        if lst[i] == current_learned_type[0]:

            start_index = i
            j = i + 1
            while j < len(lst) and lst[j] == current_learned_type[1]:
                j += 1

            pattern = lst[start_index:j]
            end_index = j - 1
            result.append((pattern, start_index, end_index))
            i = j
        else:
            i += 1
    return result


def mention_replacement(config,model,tokenizer,training_data,new_data_dict,current_type,entity_dict,type,MR_data_num,similarity_threshold=0.80):
    train_x = training_data[0]
    train_y = training_data[1]
    train_masks = training_data[2]
    train_span = training_data[3]

    new_train_x = []
    new_train_y = []
    new_train_mask = []
    new_train_span = []

    back_entities = entity_dict[type]
    back_entities = list(back_entities)
    for data_tokens, data_labels,data_mask, data_spans in new_data_dict[1]:
        new_token_ids = data_tokens[0].copy()
        new_bio_tags = data_labels[0].copy()
        new_span = data_spans[0].copy()
        new_sen_spans = []
        new_tags = []

        patterns = find_patterns(new_bio_tags,current_type)
        for pattern in patterns:
            augment_sentence_count = 0
            pattern_type = pattern[0]
            label_start = pattern[1]
            label_end = pattern[2]

            start_span = new_span[label_start]
            end_span = new_span[label_end]
            befor_tokens = new_token_ids[:start_span[0]]
            after_tokens = new_token_ids[end_span[1]+1:]
            befor_labels = new_bio_tags[:label_start]
            after_labels = new_bio_tags[label_end+1:]
            befor_span = new_span[:label_start]
            after_span = new_span[label_end+1:]

            old_token_ids = new_token_ids[start_span[0]:end_span[1]+1]
            original_entity = tokenizer.decode(old_token_ids)
            original_embedding = get_word_embedding(original_entity, model, tokenizer, config)

            len_old_token = len(old_token_ids)

            for _ in range(len(back_entities)):
                word = random.choice(back_entities)

                word_embedding = get_word_embedding(word, model, tokenizer, config)
                similarity = cosine_similarity(original_embedding, word_embedding)[0][0]
                if similarity > similarity_threshold and word.lower() != original_entity and augment_sentence_count < MR_data_num:

                    temp_tokens = []
                    word_token = tokenizer.tokenize(word)
                    word_ids = tokenizer.convert_tokens_to_ids(word_token)
                    len_new_token = len(word_ids)
                    len_word = len(word.split())

                    temp_tokens.extend(befor_tokens)
                    temp_tokens.extend(word_ids)
                    temp_tokens.extend(after_tokens)

                    length = sum([num != 0 for num in temp_tokens])
                    length = min(length, 128)
                    if (length > 128):
                        temp_tokens = temp_tokens[:128]
                    newtokens = []
                    for i in range(0, length):
                        newtokens.append(temp_tokens[i])
                    for i in range(length, 128):
                        newtokens.append(0)
                    new_train_x.append(newtokens)

                    mask = []
                    for i in range(0, length):
                        mask.append(1)
                    for i in range(length, 128):
                        mask.append(0)
                    new_train_mask.append(mask)

                    temp_label=[]
                    new_word_labe=[]
                    word_list = word.split()
                    new_word_labe.append(current_type[0])
                    for i in range(len(word_list)-1):
                        new_word_labe.append(current_type[1])
                    temp_label.extend(befor_labels)
                    temp_label.extend(new_word_labe)
                    temp_label.extend(after_labels)
                    new_train_y.append(temp_label)

                    temp_span=[]
                    this_span=[]
                    word_list = word.split()
                    sub_span_start = start_span[0]
                    last_end=0
                    for i in range(len(word_list)):
                        sub_word = word_list[i]
                        sub_word_tokens = tokenizer.tokenize(sub_word)
                        sub_word_ids = tokenizer.convert_tokens_to_ids(sub_word_tokens)
                        sub_span=(sub_span_start,sub_span_start+len(sub_word_ids)-1)
                        last_end = sub_span_start+len(sub_word_ids)-1
                        this_span.append(sub_span)
                        sub_span_start = sub_span_start+len(sub_word_ids)
                    temp_span.extend(befor_span)
                    temp_span.extend(this_span)

                    if last_end >= end_span[1]:
                        count = last_end - end_span[1]
                        for i in range(len(after_span)):
                            after_sub_span = after_span[i]
                            temp_span.append((after_sub_span[0]+count,after_sub_span[1]+count))

                    else:
                        count = end_span[1] - last_end
                        for i in range(len(after_span)):
                            after_sub_span = after_span[i]
                            temp_span.append((after_sub_span[0]-count,after_sub_span[1]-count))
                    for i, (start, end) in enumerate(temp_span):

                        index = temp_tokens.index(102)
                        real_tokens_len = index - 1
                        if start > real_tokens_len or end > real_tokens_len:
                            print(f"Warning: span {start, end} at index {i} exceeds real sequence length.")
                        if start >= 128 or end >= 128:
                            print(f"Warning: span {start, end} at index {i} exceeds sequence length.")
                    new_train_span.append(temp_span)

                    augment_sentence_count += 1

    new_train_data = [new_train_x, new_train_y, new_train_mask, new_train_span]
    return new_train_data

def label_word_replacement(config, model, tokenizer, new_data, new_data_dict, LW_type_id,label_word_dict, LW_type, similarity_threshold=0.90):

    new_train_x = []
    new_train_y = []
    new_train_mask = []
    new_train_span = []

    back_words = label_word_dict[LW_type]
    back_words = list(back_words)
    for data_tokens, data_labels, data_mask, data_spans in new_data_dict[1]:
        new_token_ids = data_tokens[0].copy()
        new_bio_tags = data_labels[0].copy()
        new_span = data_spans[0].copy()
        new_sen_spans = []
        new_tags = []
        for label_index in range(len(new_bio_tags)):
            augment_sentence_count=0
            if new_bio_tags[label_index] == LW_type_id:

                this_span = new_span[label_index]

                before_tokens = new_token_ids[:this_span[0]]
                after_tokens = new_token_ids[this_span[1]+1:]
                before_span = new_span[:label_index]
                after_span = new_span[label_index+1:]

                old_token_ids = new_token_ids[this_span[0]:this_span[1] + 1]
                original_entity = tokenizer.decode(old_token_ids)
                original_embedding = get_word_embedding(original_entity, model, tokenizer, config)

                for _ in range(len(back_words)):
                    if augment_sentence_count>50:
                        break
                    word = random.choice(back_words)
                    # word_token_ids = tokenizer.convert_tokens_to_ids(word)
                    word_embedding = get_word_embedding(word, model, tokenizer, config)
                    similarity = cosine_similarity(original_embedding, word_embedding)[0][0]
                    if similarity > similarity_threshold and word.lower() != original_entity and augment_sentence_count < 50:

                        temp_tokens = []
                        word_token = tokenizer.tokenize(word)
                        word_ids = tokenizer.convert_tokens_to_ids(word_token)
                        len_new_token = len(word_ids)
                        len_word = len(word.split())

                        temp_tokens.extend(before_tokens)
                        temp_tokens.extend(word_ids)
                        temp_tokens.extend(after_tokens)

                        length = sum([num != 0 for num in temp_tokens])
                        length = min(length, 128)
                        if (length > 128):
                            temp_tokens = temp_tokens[:128]
                        newtokens = []
                        for i in range(0, length):
                            newtokens.append(temp_tokens[i])
                        for i in range(length, 128):
                            newtokens.append(0)
                        new_train_x.append(newtokens)

                        mask = []
                        for i in range(0, length):
                            mask.append(1)
                        for i in range(length, 128):
                            mask.append(0)
                        new_train_mask.append(mask)

                        new_train_y.append(new_bio_tags)

                        temp_span = []
                        wordtoken = tokenizer.tokenize(word)
                        word_token_ids = tokenizer.convert_tokens_to_ids(wordtoken)
                        ids_len = len(word_token_ids)
                        start = this_span[0]
                        end = this_span[1]
                        new_end = start+ids_len-1
                        new_end = min(new_end, 127)
                        new_this_span=(start,new_end)
                        temp_span.extend(before_span)
                        temp_span.append(new_this_span)
                        if new_end >= end:
                            count = new_end - end
                            for i in range(len(after_span)):
                                after_sub_span = after_span[i]
                                #temp_span.append((after_sub_span[0] + count, after_sub_span[1] + count))
                                new_start = min(after_sub_span[0] + count, 127)
                                new_end = min(after_sub_span[1] + count, 127)
                                temp_span.append((new_start, new_end))
                        else:
                            count = end - new_end
                            for i in range(len(after_span)):
                                after_sub_span = after_span[i]
                                temp_span.append((after_sub_span[0] - count, after_sub_span[1] - count))
                        for i, (start, end) in enumerate(temp_span):

                            index = temp_tokens.index(102)
                            real_tokens_len = index-1
                            if start>real_tokens_len or end>real_tokens_len:
                                print(f"Warning: span {start, end} at index {i} exceeds real sequence length.")
                            if start >= 128 or end >= 128:
                                print(f"Warning: span {start, end} at index {i} exceeds sequence length.")
                        new_train_span.append(temp_span)

                        augment_sentence_count += 1


    new_train_data = [new_train_x, new_train_y, new_train_mask, new_train_span]
    return new_train_data

def get_correct_label_data(config,stage,model,prev_model,training_data,learned_types,prev_learned_types,current_learned_type,streams_indexed,entity_dict,label_word_dict,id2type,typeList,MR_data_num,SR_similarity_threshold,MR_similarity_threshold):
    if stage == 1:
        batchsize = config['batch_size_one_step']
    else:
        batchsize = config['batch_size_exemplar']
    stage_loader = get_data_loader_bert_prompt(config, stage, training_data,batch_size=batchsize)
    new_train_x=[]
    new_train_y=[]
    new_train_mask=[]
    new_train_span=[]

    noAug_train_x=[]
    noAug_train_y = []
    noAug_train_mask = []
    noAug_train_span = []
    for bt, batch in enumerate(tqdm(stage_loader)):
        #optimizer.zero_grad()

        train_x, train_y, train_masks, train_span = zip(*batch)

        train_y_list = train_y
        org_train_x = train_x
        org_train_mask = train_masks
        org_train_span = train_span

        noAug_train_x.extend(org_train_x)
        noAug_train_y.extend(train_y_list)
        noAug_train_mask.extend(org_train_mask)
        noAug_train_span.extend(org_train_span)


        train_x = torch.LongTensor(train_x).to(config['device'])
        train_masks = torch.LongTensor(train_masks).to(config['device'])
        train_y = [torch.LongTensor(item).to(config['device']) for item in train_y]
        train_span = [torch.LongTensor(item).to(config['device']) for item in train_span]

        pre_return = prev_model(train_x, train_masks, train_span)
        pre_outputs = pre_return['outputs']
        valid_mask_eval_op = torch.BoolTensor([idx in prev_learned_types for idx in range(config['class_num'] + 1)]).to(
            config['device'])

        eval_outputs = pre_outputs[:, valid_mask_eval_op].squeeze(-1)
        predict = eval_outputs.argmax(-1).cpu().numpy().tolist()

        current_label = torch.cat(train_y).cpu().numpy().tolist()
        change_label = predict.copy()

        change_label = []
        for pred, curr in zip(predict, current_label):
            if curr in current_learned_type:
                change_label.append(curr)
            else:
                change_label.append(pred if pred in prev_learned_types else 0)

        new_label = []
        lengths = [len(sub_list) for sub_list in train_y_list]
        start = 0
        for yindex in range(len(lengths)):
            #start = yindex
            temp_label = change_label[start:start+lengths[yindex]]
            start = start + lengths[yindex]
            new_label.append(temp_label)

        new_train_x.extend(org_train_x)
        new_train_y.extend(new_label)
        new_train_mask.extend(org_train_mask)
        new_train_span.extend(org_train_span)
    new_data=[new_train_x,new_train_y,new_train_mask,new_train_span]
    new_learned_types = [i for i in learned_types if i != 0]
    new_data_dict = get_data_dict(new_data, new_learned_types)

    SR_data = synonym_replacement_pretrained(config, model, model.tokenizer, new_data, new_data_dict, new_learned_types,SR_similarity_threshold)

    MR_data_x = []
    MR_data_y = []
    MR_data_mask = []
    MR_data_span = []
    for i in range(stage+1):
        type = typeList[i]
        update_types = streams_indexed[i]
        MR_sub_data = mention_replacement(config, model, model.tokenizer, new_data, new_data_dict, update_types,entity_dict, type,MR_data_num, MR_similarity_threshold)

        MR_data_x.extend(MR_sub_data[0])
        MR_data_y.extend(MR_sub_data[1])
        MR_data_mask.extend(MR_sub_data[2])
        MR_data_span.extend(MR_sub_data[3])
    MR_data=[MR_data_x,MR_data_y,MR_data_mask,MR_data_span]

    if config['argumentData']=='SR':
        new_training_data = get_mixed_data(SR_data, None, new_data)
    elif config['argumentData']=='MR':
        new_training_data = get_mixed_data(None, MR_data, new_data)
    elif config['argumentData']=='SMR':
        new_training_data = get_mixed_data(SR_data, MR_data, new_data)
    else:
        new_training_data = [noAug_train_x,noAug_train_y,noAug_train_mask,noAug_train_span]


    return new_training_data





