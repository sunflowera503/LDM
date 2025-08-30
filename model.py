import torch
from transformers import BertModel, BertTokenizer
import torch.nn as nn


class BertNER(nn.Module):
    def __init__(self, config,class_num,input_map=False):
        super().__init__()
        self.backbone = BertModel.from_pretrained(config["pretrained_model"])
        if not config['no_freeze_bert']:
            for _, param in list(self.backbone.named_parameters()):
                param.requires_grad = False
        else:
            print("Update bert parameters")
        self.is_input_mapping = input_map
        self.tokenizer = BertTokenizer.from_pretrained(config["pretrained_model"])
        self.input_dim = self.backbone.config.hidden_size
        self.dropout = nn.Dropout(config['dropout_rate'])
        self.fc = nn.Linear(self.input_dim, class_num)

        self.hidden_dim1 = 512
        self.hidden_dim2 = 256
        self.fc1 = nn.Linear(self.input_dim, self.hidden_dim1)
        self.fc2 = nn.Linear(self.hidden_dim1, self.hidden_dim2)
        self.fc3 = nn.Linear(self.hidden_dim2, class_num)


        if self.is_input_mapping:
            self.map_hidden_dim = 768
            self.map_input_dim =  self.input_dim * 2
            self.input_map = nn.Sequential(
                nn.Linear(self.map_input_dim, self.map_hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1),
            )
            self.fc = nn.Linear(self.map_hidden_dim, class_num)


    def forward(self, x, masks, span=None, aug=None):
        # x = self.backbone(x) #TODO: test use
        return_dict = {}
        backbone_output = self.backbone(x, attention_mask = masks)

        x, pooled_feat = backbone_output[0], backbone_output[1]
        context_feature = x.view(-1, x.shape[-1])
        return_dict['reps'] = x[:, 0, :].clone()

        if span != None:
            outputs, trig_feature = [], []
            for i in range(len(span)):#
                if self.is_input_mapping:
                    x_cdt = torch.stack([torch.index_select(x[i], 0, span[i][:, j]) for j in range(span[i].size(-1))])
                    x_cdt = x_cdt.permute(1, 0, 2)
                    x_cdt = x_cdt.contiguous().view(x_cdt.size(0), x_cdt.size(-1) * 2)
                    opt = self.input_map(x_cdt)
                else:
                    opt = torch.index_select(x[i], 0, span[i][:, 0]) + torch.index_select(x[i], 0, span[i][:, 1])
                    # x = x_cdt.permute(1, 0, 2)

                trig_feature.append(opt)
            trig_feature = torch.cat(trig_feature)

        trig_feature = torch.relu(self.fc1(trig_feature))
        trig_feature = self.dropout(trig_feature)  # Dropout
        trig_feature = torch.relu(self.fc2(trig_feature))
        trig_feature = self.dropout(trig_feature)  # Dropout
        outputs = self.fc3(trig_feature)
        #outputs = self.fc3(trig_feature)
        return_dict['context_feat_mean'] = x.mean(dim=1)
        return_dict['outputs'] = outputs
        return_dict['context_feat'] = context_feature
        return_dict['trig_feat'] = trig_feature

        return return_dict


    def forward_backbone(self, x, masks):
        x = self.backbone(x, attention_mask = masks)
        outputs = x[0]
        return outputs

    def forward_input_map(self, x):
        return self.input_map(x)

    def aug_forward_backbone(self, x, masks):
        x = self.backbone(x, attention_mask = masks)
        x = x.last_hidden_state.mean(dim=1)
        return x

