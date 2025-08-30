
import random
import torch.nn.functional as F

import torch
from torch import nn
from torch.amp import autocast, GradScaler

def get_streams_label_list(entity_list,schema):
    default_label_list=[]

    if schema=='IO':
        for e in entity_list:
            default_label_list.append('I-'+str(e))
    elif schema=='BIO':
        for e in entity_list:
            sub_label_list = []
            sub_label_list.append('B-'+str(e))
            sub_label_list.append('I-'+str(e))#default_babel_list{'O','B-location','I-location','B-misc','I-misc','B-organisation','I-organisation','B-person','I-person'}
            default_label_list.append(sub_label_list)
    elif schema=='BIOES':
        for e in entity_list:
            default_label_list.append('B-'+str(e))
            default_label_list.append('I-'+str(e))
            default_label_list.append('E-'+str(e))
            default_label_list.append('S-'+str(e))

    return default_label_list
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

class NERMultiLabelContrastiveLoss(nn.Module):
    def __init__(self,config, margin=0.5, temperature=1):
        super(NERMultiLabelContrastiveLoss, self).__init__()
        self.margin = margin
        self.temperature = temperature
        self.cosine_similarity = nn.CosineSimilarity(dim=-1)
        self.config = config

    def forward(self, features, label_overlap):
        device = self.config['device']
        features = torch.nn.functional.normalize(features, p=2, dim=1)
        batch_size = features.shape[0]

        similarity_matrix = torch.nn.functional.cosine_similarity(
            features.unsqueeze(1),
            features.unsqueeze(0),
            dim=-1
        )

        positive_mask = label_overlap.clone().fill_diagonal_(False)
        negative_mask = ~label_overlap
        #print("Positive mask sum:", positive_mask.sum())
        #print("Negative mask sum:", negative_mask.sum())

        positive_mask = positive_mask.to(device)
        negative_mask = negative_mask.to(device)

        #similarities = similarity_matrix / self.temperature
        similarities = similarity_matrix.float() / self.temperature

        max_similarity = similarities.max(dim=1, keepdim=True)[0]
        similarities = similarities - max_similarity

        exp_similarities = torch.exp(similarities)


        eps = 1e-8
        denominator = exp_similarities.masked_fill(~(positive_mask | negative_mask), 0).sum(dim=1, keepdim=True) + eps

        pos_exp_similarities = exp_similarities.masked_fill(~positive_mask, 0)
        numerator = pos_exp_similarities.sum(dim=1, keepdim=True)+ eps


        if (denominator == 1e-8).all():
            return torch.tensor(0.0, requires_grad=True).to(device)

        loss = -torch.log(numerator / denominator)


        valid_pairs = positive_mask.sum()
        if valid_pairs > 0:
            loss = loss.sum() / valid_pairs
        else:
            loss = torch.tensor(0.0, requires_grad=True).to(device)
        #print("similarities: ", similarities)
        #print("exp_similarities: ", exp_similarities)
        #print("numerator: ", numerator)
        #print("denominator: ", denominator)
        return loss


def get_mixed_data(new_training_SR_data,new_training_MR_data,training_data):
    SR_train_x = []
    SR_train_y = []
    SR_train_mask = []
    SR_train_span = []
    MR_train_x = []
    MR_train_y = []
    MR_train_mask = []
    MR_train_span = []


    if new_training_SR_data:
        SR_train_x = new_training_SR_data[0]
        SR_train_y = new_training_SR_data[1]
        SR_train_mask = new_training_SR_data[2]
        SR_train_span = new_training_SR_data[3]
    if new_training_MR_data:
        MR_train_x = new_training_MR_data[0]
        MR_train_y = new_training_MR_data[1]
        MR_train_mask = new_training_MR_data[2]
        MR_train_span = new_training_MR_data[3]

    train_x = training_data[0]
    train_y = training_data[1]
    train_mask = training_data[2]
    train_span = training_data[3]

    new_train_x = []
    new_train_y = []
    new_train_mask = []
    new_train_span = []

    if new_training_SR_data:
        new_train_x.extend(SR_train_x)
        new_train_y.extend(SR_train_y)
        new_train_mask.extend(SR_train_mask)
        new_train_span.extend(SR_train_span)
    if new_training_MR_data:
        new_train_x.extend(MR_train_x)
        new_train_y.extend(MR_train_y)
        new_train_mask.extend(MR_train_mask)
        new_train_span.extend(MR_train_span)


    # new_train_x.extend(LW_train_x)
    new_train_x.extend(train_x)
    # new_train_y.extend(LW_train_y)
    new_train_y.extend(train_y)
    # new_train_mask.extend(LW_train_mask)
    new_train_mask.extend(train_mask)
    # new_train_span.extend(LW_train_span)
    new_train_span.extend(train_span)

    new_data = [new_train_x,new_train_y,new_train_mask,new_train_span]
    return new_data


