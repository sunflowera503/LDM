import torch
import numpy as np
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from input_reader import data_set_bert_prompt


class Exemplars():
    def __init__(self,config) -> None:
        # self.exemplars = {}
        self.learned_nums = 0
        self.memory_size = config['enum'] * self.learned_nums if config['fixed_enum'] else config['enum']
        self.exemplars_x = []
        self.exemplars_mask = []
        self.exemplars_y = []
        self.exemplars_span = []
        self.radius = {}
        self.new_data = {}

    def __len__(self):
        return self.memory_size

    def get_exemplar_loader(self):
        x = [item for t in self.exemplars_x for item in t]
        y = [item for t in self.exemplars_y for item in t]
        mask = [item for t in self.exemplars_mask for item in t]
        span = [item for t in self.exemplars_span for item in t]
        return (x, mask, y, span, self.radius)

    def rm_exemplars(self, exemplar_num):
        if self.exemplars_x != [] and exemplar_num > len(self.exemplars_x[0]):
            self.exemplars_x = [i[:exemplar_num] for i in self.exemplars_x]
            self.exemplars_mask = [i[:exemplar_num] for i in self.exemplars_mask]
            self.exemplars_y = [i[:exemplar_num] for i in self.exemplars_y]
            self.exemplars_span = [i[:exemplar_num] for i in self.exemplars_span]
    #生成伪样本
    def generate_relation_data(self,protos, relation_standard):
        relation_data = []
        relation_sample_nums = 50
        difference = np.random.normal(loc=0, scale=1,size=relation_sample_nums)
        for diff in difference:
            relation_data.append(protos + diff * relation_standard)
        return relation_data

    def set_exemplars(self, model: nn.Module, exemplar_loader: DataLoader, learned_nums,enum, config):
        self.learned_nums = learned_nums - 3 if learned_nums > 0 else 1
        if config['fixed_enum']:
            exemplar_num = enum
            self.memory_size = exemplar_num * self.learned_nums#2
        else:
            exemplar_num = int(self.memory_size / self.learned_nums)
            self.rm_exemplars(exemplar_num)
        rep_dict, data_dict = {}, {}
        model.eval()
        with torch.no_grad():
            #print("Setting exemplars, loading exemplar batch:")
            for batch in tqdm(exemplar_loader):  # 64batch_size
                data_x, data_y, data_masks, data_span = zip(*batch)
                # tensor_x = torch.LongTensor(data_x).to('cpu')
                # tensor_masks = torch.LongTensor(data_masks).to('cpu')
                tensor_x = torch.LongTensor(data_x).to(config['device'])
                tensor_masks = torch.LongTensor(data_masks).to(config['device'])
                rep = model.forward_backbone(tensor_x, tensor_masks)  # 64,122,768，10,122,768

                for i in range(rep.size(0)):
                    for j, label in enumerate(data_y[i]):
                        if label != 0:
                            if not label in rep_dict:
                                rep_dict[label], data_dict[label] = [], []
                            # data_dict[label].append([data_x[i], data_y[i], data_masks[i], data_span[i]])
                            data_dict[label].append([data_x[i], [label], data_masks[i], [data_span[i][j]]])
                            rep_dict[label].append(rep[i, 0, :].squeeze(0))

            for l, reps in rep_dict.items():
                reps = torch.stack(reps)
                radius = torch.mean(torch.var(reps, dim=0)) if reps.shape[0] > 1 else torch.tensor(0).to(config['device'])
                # dt, lb, sp = zip(*data_dict[l])
                data_ls = data_dict[l]
                if exemplar_num > reps.size(0):
                    repeat_times = int(exemplar_num / reps.size(0)) + 1
                    reps = reps.repeat(repeat_times, 1)
                    data_ls = data_ls * repeat_times
                data_ls = np.asarray(data_ls, dtype=object)
                prototype_rep = reps.mean(0)
                dist = torch.sqrt(torch.sum(torch.square(prototype_rep - reps), dim=1))
                reps_num = exemplar_num
                topk_dist_idx = torch.topk(dist, reps_num, largest=False).indices.to('cpu')
                data_topk = data_ls[topk_dist_idx.numpy()]
                self.exemplars_x.append(list(data_topk[:, 0]))
                self.exemplars_y.append(list(data_topk[:, 1]))

                self.exemplars_mask.append(list(data_topk[:, 2]))
                self.exemplars_span.append(list(data_topk[:, 3]))
                self.radius[l] = radius


    def build_stage_loader(self, dataset,batchsize, collate_fn=lambda x: x, if_memory=True):
        if if_memory:
            x = [item for t in self.exemplars_x for item in t]
            y = [item for t in self.exemplars_y for item in t]
            mask = [item for t in self.exemplars_mask for item in t]
            span = [item for t in self.exemplars_span for item in t]

            dataset.extend(x, y, mask, span)

        return DataLoader(dataset=dataset, batch_size=batchsize, shuffle=True, collate_fn=collate_fn,
                          drop_last=False)

    def get_simple_data(self,current_all_train_data):
        x = [item for t in self.exemplars_x for item in t]
        y = [item for t in self.exemplars_y for item in t]
        mask = [item for t in self.exemplars_mask for item in t]
        span = [item for t in self.exemplars_span for item in t]

        data_tokens, data_labels, data_masks, data_spans = [], [], [], []
        for index in range(len(x)):
            thistexttoken = x[index]
            thislabel = y[index]

            if thislabel[0] in [1,2]:
                data = current_all_train_data[0]
                batch_size = 32
            elif thislabel[0] in [3,4]:
                data = current_all_train_data[1]
                batch_size = 4
            else:
                data = current_all_train_data[2]
                batch_size = 4
            #找到最原始data中的数据
            data = data_set_bert_prompt(data)

            data_loader = DataLoader(
                dataset=data,
                batch_size=batch_size,
                shuffle=True,
                pin_memory=True,
                collate_fn=lambda x: x,
                drop_last=False)

            for idx, task_data in enumerate(tqdm(data_loader)):
                train_x, train_y, train_masks, train_span = zip(*task_data)
                for dt in range(len(train_y)):
                    if thistexttoken == train_x[dt]:
                        data_tokens.append(thistexttoken)
                        data_labels.append(train_y[dt])
                        data_masks.append(train_masks[dt])
                        data_spans.append(train_span[dt])

        simpledata = [data_tokens,data_labels,data_masks,data_spans]
        new_sample_data = deleteTokenConstruct(simpledata)

        return new_sample_data

    def build_stage_all_loader(self, dataset,new_sample_data,collate_fn=lambda x: x):
        x = new_sample_data[0]
        y = new_sample_data[1]
        mask = new_sample_data[2]
        span = new_sample_data[3]

        dataset.extend(x, y, mask, span)

        return DataLoader(dataset=dataset, batch_size=4, shuffle=True, collate_fn=collate_fn,
                          drop_last=False)





