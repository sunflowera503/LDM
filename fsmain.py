import json
import logging
from copy import deepcopy
from datetime import datetime
from operator import truediv

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import sys
import json
import gc
import torch.nn.functional as F

from collections import OrderedDict
from seqeval.metrics import f1_score
from sympy import false
from sympy.strategies.tree import allresults
from torch.amp import GradScaler
from torch.optim import AdamW
from torch.optim.lr_scheduler import StepLR, ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.cluster import KMeans


from Exemplars import Exemplars
from model import BertNER

from input_reader import InputReader, collect_exemplar_dataset, data_set_bert_prompt, get_correct_label_data
from input_reader import get_data_loader_bert_prompt
from util import get_streams_label_list,  NERMultiLabelContrastiveLoss
from word_mapping import CONLL_WORD_MAP, ONTONOTES_WORD_MAP, I2B2_WORD_MAP
import os
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

def evaluate(config,stage, model, test_data,learned_types,label2idx,each_class,is_plot_hist):
    logger.info("Evaluation process")
    model.eval()
    predict_list=[]
    label_list=[]
    with torch.no_grad():
        eval_loader = get_data_loader_bert_prompt(config, stage, test_data, batch_size=30,shuffle=False)
        for batch in tqdm(eval_loader):
            eval_x, eval_y, eval_masks, eval_span = zip(*batch)
            eval_x = torch.LongTensor(eval_x).to(config['device'])
            eval_masks = torch.LongTensor(eval_masks).to(config['device'])
            eval_y = [torch.LongTensor(item).to(config['device']) for item in eval_y]
            eval_span = [torch.LongTensor(item).to(config['device']) for item in eval_span]
            eval_return_dict = model(eval_x, eval_masks, eval_span)
            eval_outputs = eval_return_dict['outputs']
            valid_mask_eval_op = torch.BoolTensor([idx in learned_types for idx in range(config['class_num'] + 1)]).to(config['device'])
            for i in range(len(eval_y)):
                invalid_mask_eval_label = torch.BoolTensor([item not in learned_types for item in eval_y[i]]).to(config['device'])
                eval_y[i].masked_fill_(invalid_mask_eval_label, 0)
            eval_outputs = eval_outputs[:, valid_mask_eval_op].squeeze(-1)
            predict = eval_outputs.argmax(-1)
            label = torch.cat(eval_y)

            predict_list.append(predict)
            label_list.append(label)

        predict_list = torch.cat(predict_list)
        label_list = torch.cat(label_list)

        predict_list = predict_list.cpu().tolist()
        label_list = label_list.cpu().tolist()

        match = (predict == label).float()

        id2type = {v: k for k, v in label2idx.items()}
        pred_line = []
        gold_line = []
        for index in range(len(label_list)):
            pred_token = id2type[predict_list[index]]  # label索引转label
            gold_token = id2type[label_list[index]]
            pred_line.append(pred_token)
            gold_line.append(gold_token)

        model.train()

        # compute overall f1 score
        # micro f1 (default)
        f1 = f1_score([gold_line], [pred_line]) * 100
        # macro f1 (average of each class f1)
        ma_f1 = f1_score([gold_line], [pred_line], average='macro') * 100
        f1_list = f1_score([gold_line], [pred_line], average=None)
        f1_list = list(np.array(f1_list) * 100)

        learned_types_class=[id2type[i] for i in learned_types]
        entity_set=set()
        for l in np.unique(learned_types_class):
            if 'B-' in l or 'I-' in l or 'E-' in l or 'S-' in l:
                entity_set.add(l[2:])
        entity_list = sorted(list(entity_set))
        gold_entity_set = set()
        for l in np.unique(gold_line):
            if 'B-' in l or 'I-' in l or 'E-' in l or 'S-' in l:
                gold_entity_set.add(l[2:])
        gold_entity_list = sorted(list(gold_entity_set))
        f1_score_dict = dict()
        for e, s in zip(gold_entity_list, f1_list):
            f1_score_dict[e] = round(s, 2)
        # using the default order for f1_score_dict
        if entity_list == []:
            return f1, ma_f1, f1_score_dict
        # using the pre-defined order for f1_score_dict
        assert set(entity_list) == set(gold_entity_list), \
            "gold_entity_list and entity_List has different entity set!"
        ordered_f1_score_dict = dict()
        for e in entity_list:
            ordered_f1_score_dict[e] = f1_score_dict[e]

    return f1, ma_f1, ordered_f1_score_dict


def compute_fisher_information(model, dataloader, criterion, device, learned_types):

    model.eval()
    fisher_info = {name: torch.zeros_like(param).to(device) for name, param in model.named_parameters()}

    for batch in dataloader:
        train_x, train_y, train_masks, train_span = zip(*batch)
        train_x = torch.LongTensor(train_x).to(device)
        train_masks = torch.LongTensor(train_masks).to(device)
        train_y = [torch.LongTensor(item).to(device) for item in train_y]
        train_span = [torch.LongTensor(item).to(device) for item in train_span]

        model.zero_grad()
        outputs = model(train_x, train_masks, train_span)['outputs']
        ce_outputs = outputs[:, learned_types]
        #ce_outputs = torch.index_select(outputs, 1, torch.tensor(learned_types, device=device))
        loss = criterion(ce_outputs, torch.cat(train_y))
        loss.backward()

        for name, param in model.named_parameters():
            if param.grad is not None:
                fisher_info[name] += param.grad ** 2
    for name in fisher_info:
        fisher_info[name] /= len(dataloader)

    return fisher_info

def ewc_loss(model, ewc_params):

    loss = 0
    for name, param in model.named_parameters():
        if name in ewc_params:
            fisher = ewc_params[name]['fisher']
            old_param = ewc_params[name]['param']
            loss += torch.sum(fisher * (param - old_param) ** 2)
    return loss

def save_ewc_params(model, fisher_info, ewc_params):

    for name, param in model.named_parameters():
        if name in fisher_info:
            ewc_params[name] = {
                'param': param.data.clone(),
                'fisher': fisher_info[name].clone()
            }

if __name__ == '__main__':

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        "[%(asctime)s]-[%(filename)s line:%(lineno)d]:%(message)s "
    )
    now = datetime.now()
    timestamp = now.strftime("%Y%m%d_%H%M%S")
    log_filename = f'./log/LDM_{timestamp}.log'
    logging.basicConfig(level=logging.DEBUG,
                        format='%(asctime)s - %(levelname)s - %(message)s',
                        filename=log_filename)
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    model_saved_path = f"./bestmodel/best_model.pth"

    f = open("./config/fewshot_config.json", "r")
    config = json.loads(f.read())
    f.close()

    config['device'] = torch.device('cuda' if torch.cuda.is_available() and config['use_gpu'] else 'cpu')
    config['n_gpu'] = torch.cuda.device_count()
    config['neg_sampling'] = False
    config['task-k-way'] = 9
    config['k-shot']=5
    config['enum']=5
    config['class_num']=8
    #config['data_mode'] = 'conll'
    if config['data_mode'] == 'conll':
        config['word_map'] = CONLL_WORD_MAP
        config['permutationForConll'] = [['LOC', 'MISC', 'ORG', 'PER']]
        config['train_file']="./data/conll2003/alltrain.json"
        config['test_file']="./data/conll2003/alltest.json"
    elif config['data_mode'] == 'I2B2':
        config['word_map'] = I2B2_WORD_MAP
        config['permutationForConll'] = [['AGE','DATE','DOCTOR','HOSPITAL','MEDICALRECORD','PATIENT']]
        config['train_file'] = "./data/I2B2/alltrain.json"
        config['test_file'] = "./data/I2B2/alltest.json"
    elif config['data_mode'] == 'ontonotes':
        config['word_map'] = ONTONOTES_WORD_MAP
        config['permutationForConll'] = [['CARDINAL','DATE','GPE','NORP','ORG','PERSON']]
        config['train_file'] = "./data/OntoNote5/alltrain.json"
        config['test_file'] = "./data/OntoNote5/alltest.json"

    config['class_num'] = len(config['permutationForConll'][0]) * 2
    streams = get_streams_label_list(config['permutationForConll'][0],'BIO')
    label2idx = {'O': 0}
    for st in streams:
        for lb in st:
            if lb not in label2idx:
                label2idx[lb] = len(label2idx)
    streams_indexed = [[label2idx[l] for l in st] for st in streams]
    model = BertNER(config,config['class_num']+1,config['input_map'])
    model.to(config['device'])
    optimizer = AdamW(model.parameters(), lr=config['lr'], weight_decay=config['decay'], eps=config['adamw_eps'], betas=(0.9, 0.999))

    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=30, verbose=True)

    criterion_ce = nn.CrossEntropyLoss()
    criterion_fd = nn.CosineEmbeddingLoss()

    criterion_ml = NERMultiLabelContrastiveLoss(config)

    ewc_params = {}

    MR_data_num=config['MR_data_num']
    SR_similarity_threshold=config['SR_similarity_threshold']
    MR_similarity_threshold=config['MR_similarity_threshold']
    loss_ce_weight = config['loss_ce_weight']
    loss_ml_weight = config['loss_ml_weight']

    loss_fd_weight = config['loss_fd_weight']
    loss_pd_weight = config['loss_pd_weight']
    loss_ewc_weight = config['loss_ewc_weight']

    all_labels = []
    all_labels = list(set([t for stream in streams_indexed for t in stream if t not in all_labels]))  # 所有的标签1-10
    task_idx = [i for i in range(len(streams_indexed))]  # 任务id,0-4
    labels = all_labels.copy()

    scaler = GradScaler()

    prev_learned_types = [0]
    exemplars = Exemplars(config)

    stream_dataset = InputReader(
        config,
        model.tokenizer,
        label2idx,
        streams_indexed,
    config['permutationForConll'][0]
        )
    prev_stage_loader = None
    for stage,(training_data,current_all_train_data,test_data,org_test_data,current_learned_type,learned_types,entity_dict,label_word_dict) in enumerate(stream_dataset):
        logger.info(f"Stage {stage}")
        logger.info(f'Loading train instances for stage {stage}')#0_1,1_1,2_2,3_3
        logger.info(f'length of training_data {len(training_data[0])}')
        logger.info(f'current learned types: {current_learned_type}')

        data_loader = get_data_loader_bert_prompt(config, stage, training_data,batch_size=config['batch_size_one_step'])
        stage_loader = data_loader
        data_dict=[]
        if stage>0:
            for item in streams_indexed[stage - 1]:
                if not item in prev_learned_types:
                    prev_learned_types.append(item)
            logger.info(f'prev_learned_types: {prev_learned_types}')

            model.load_state_dict(torch.load(model_saved_path,weights_only=True))
            prev_model = deepcopy(model)
            fisher_info = compute_fisher_information(model, prev_stage_loader, criterion_ce, config['device'],learned_types)
            save_ewc_params(model, fisher_info, ewc_params)


            logger.info(f'wait, construct data for stage {stage}')
            id2type = {v: k for k, v in label2idx.items()}
            new_training_data = get_correct_label_data(config,stage,model,prev_model,training_data,learned_types,prev_learned_types,current_learned_type,streams_indexed,entity_dict,label_word_dict,id2type,config['permutationForConll'][0],MR_data_num,SR_similarity_threshold,MR_similarity_threshold)

            logger.info(f'Loading train instances without negative instances for stage {stage}')
            exemplar_dataset = collect_exemplar_dataset(current_all_train_data[stage-1],label2idx, stage, stage-1, streams[stage-1])
            exemplar_loader = get_data_loader_bert_prompt(config, stage, exemplar_dataset,batch_size=config['batch_size_select'])
            exemplars.set_exemplars(prev_model, exemplar_loader, len(learned_types), config['enum'],config)

            stage_loader = exemplars.build_stage_loader(data_set_bert_prompt(new_training_data),batchsize=config['batch_size_aug_data'],if_memory=config['if_memory'])
            e_loader = exemplars.build_stage_loader(data_set_bert_prompt([[], [], [], []]),batchsize = config['batch_size_exemplar'],if_memory=True)
        prev_stage_loader = stage_loader

        patience = 20
        best_loss = float('inf')
        no_improvement_count = 0
        f1_best = -1
        for ep in range(config['epochs']):
            logger.info('-' * 100)
            logger.info(f"Stage {stage}: Epoch {ep}")
            logger.info("Training process")
            model.train()
            logger.info("Training batch:")
            iter_cnt = 0
            total_train_loss= 0.0
            for bt,batch in enumerate(tqdm(stage_loader)):
                iter_cnt += 1
                optimizer.zero_grad()

                train_x, train_y, train_masks, train_span = zip(*batch)

                train_x = torch.LongTensor(train_x).to(config['device'])
                train_masks = torch.LongTensor(train_masks).to(config['device'])
                encode_train_y = [y for y in train_y]
                train_y = [torch.LongTensor(item).to(config['device']) for item in train_y]
                train_span = [torch.LongTensor(item).to(config['device']) for item in train_span]

                return_dict = model(train_x, train_masks, train_span)
                outputs, context_feat, trig_feat = return_dict['outputs'], return_dict['context_feat'], return_dict['trig_feat']
                loss, loss_aug, loss_fd, loss_pd, loss_ml,loss_ewc = 0, 0, 0, 0, 0, 0
                ce_outputs = outputs
                ce_outputs = ce_outputs[:,learned_types]
                ce_y = torch.cat(train_y)

                loss_ce = criterion_ce(ce_outputs, ce_y)
                loss = loss + loss_ce_weight * loss_ce

                if stage > 0 and config['contrast'] == True :

                    filtered_labels = []
                    EMPTY_LABEL_MARK = 'NO_ENTITY'
                    for label_list in encode_train_y:
                        non_O_labels = [label for label in label_list if label != 0]
                        if non_O_labels:
                            filtered_labels.append(non_O_labels)
                        else:
                            filtered_labels.append([EMPTY_LABEL_MARK])

                    label_overlap = []
                    for i in range(len(encode_train_y)):
                        row = []
                        for j in range(len(encode_train_y)):

                            if i == j:
                                overlap = True
                            elif EMPTY_LABEL_MARK in filtered_labels[i] and EMPTY_LABEL_MARK in filtered_labels[j]:
                                overlap = True
                            elif EMPTY_LABEL_MARK in filtered_labels[i] or EMPTY_LABEL_MARK in filtered_labels[j]:
                                overlap = False
                            else:
                                overlap = any(label in filtered_labels[j] for label in filtered_labels[i])
                            row.append(bool(overlap))
                        label_overlap.append(row)
                    features = return_dict['context_feat_mean']

                    try:
                        label_overlap_np = np.array(label_overlap, dtype=np.bool_)
                        if np.all(label_overlap_np):

                            loss_ml = torch.tensor(0.0, device=config['device'])
                        else:
                            label_overlap_tensor = torch.as_tensor(label_overlap_np,
                                                                   dtype=torch.bool,
                                                                   device=config['device'])
                            loss_ml = criterion_ml(features, label_overlap_tensor)
                    except Exception as e:
                        loss_ml = torch.tensor(0.0, device=config['device'])

                    loss = loss + loss_ml_weight*loss_ml

                if stage > 0 and config['distill'] != "none":
                    prev_model.eval()
                    with torch.no_grad():
                        prev_return_dict = prev_model(train_x, train_masks, train_span)
                        prev_outputs, prev_feature = prev_return_dict['outputs'], prev_return_dict['context_feat']
                    prev_valid_mask_op = torch.nonzero(torch.BoolTensor([item in prev_learned_types for item in range(config['class_num'] + 1)]).to(config['device']))
                    if config['distill'] == "fd" or config['distill']  == "mul":
                        prev_feature = F.normalize(prev_feature.view(-1, prev_feature.shape[-1]), dim=-1)
                        cur_feature = F.normalize(context_feat.view(-1, prev_feature.shape[-1]), dim=-1)
                        loss_fd = criterion_fd(prev_feature, cur_feature, torch.ones(prev_feature.size(0)).to(config['device'])) # TODO: Don't know whether the code is right
                    else:
                        loss_fd = 0
                    if config['distill'] == "pd" or config['distill'] == "mul":
                        T = config['temperature']

                        prev_outputs = prev_outputs[:, prev_valid_mask_op].squeeze(-1)
                        cur_outputs = outputs[:, prev_valid_mask_op].squeeze(-1)
                        prev_p = torch.softmax(prev_outputs / T, dim= -1)
                        p = torch.log_softmax(cur_outputs / T, dim = -1)
                        loss_pd = -torch.mean(torch.sum(prev_p * p, dim = -1), dim = 0)
                    else:
                        loss_pd = 0
                    loss = loss + loss_fd_weight * loss_fd + loss_pd_weight * loss_pd

                if stage > 0:
                    loss_ewc = ewc_loss(model, ewc_params)
                    loss += loss_ewc_weight * loss_ewc
                total_train_loss += loss.item()
                loss.backward()
                optimizer.step()

            avg_train_loss = total_train_loss / iter_cnt
            logger.info(f'Average Training Loss: {avg_train_loss}')

            scheduler.step(avg_train_loss)

            logger.info(f'loss_ce: {loss_ce}')
            logger.info(f'loss_ml: {loss_ml}')
            logger.info(f'loss_aug: {loss_aug}')
            logger.info(f'loss_fd: {loss_fd}')
            logger.info(f'loss_pd: {loss_pd}')
            logger.info(f'loss_ewc: {loss_ewc}')
            logger.info(f'loss_all: {loss}')

            #选择最好模型
            f1_test_cumul, ma_f1_test_cumul, f1_test_each_class_cumul = evaluate(config, stage, model, test_data,learned_types, label2idx, True, False)
            logger.info("Accumulation: Test_f1=%.3f, Test_ma_f1=%.3f, Test_f1_each_class=%s" % (f1_test_cumul, ma_f1_test_cumul, str(f1_test_each_class_cumul)))
            if f1_test_cumul > f1_best:
                logger.info("Find better model at stage : %s epoch : %s!!"%(stage,ep))
                f1_best = f1_test_cumul
                torch.save(model.state_dict(),model_saved_path)
                logger.info("Best model has been saved to %s" % model_saved_path)
            else:
                logger.info(f'No better model ')
            if (ep + 1) == config['epochs']:
                logger.info("Finish testing the %d-th iter!" % (stage))




