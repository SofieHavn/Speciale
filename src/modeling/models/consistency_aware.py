import torch
import torch.nn as nn


class SCAD(nn.Module):
    def __init__(self, in_channels):
        super(SCAD, self).__init__()

        self.pool = nn.AvgPool2d(kernel_size=7, stride=7)
        self.channelwise_attn = nn.Sequential(
                    nn.Linear(in_channels, in_channels//16),
                    nn.ReLU(),
                    nn.Linear(in_channels // 16, in_channels),
                    nn.Sigmoid()
                )

    def forward(self, x):
        b, c, h, w = x.size()

        # b x 2048 x 7 x 7 -> b x 2048 x 1 x 1
        y = self.pool(x)

        # b x 2048 x 1 x 1 -> b x 2048
        y = y.view(b, c)

        # channel-wise attention
        a_c = self.channelwise_attn(y)

        # b x 2048 -> b x 2048 x 1 x 1
        a_c = a_c.view(b, c, 1, 1)

        # spatial pooling: step 1
        # b x 2048 x 7 x 7 -> b x 1 x 7 x 7  
        spatial_map = torch.mean(x, dim=1, keepdim=True)
 
        # spatial pooling: step 2
        max_values = torch.amax(spatial_map, dim=(2, 3), keepdim=True)
        # avoid zero division, b x 1 x 7 x 7
        a_s = spatial_map / (max_values + 1e-8)

        # [b, 1, 7, 7] * [b, 2048, 7, 7] * [b, 2048, 1, 1] -> [b, 2048, 7, 7]
        f_k = a_s * x * a_c

        return f_k

class ConsistencyAware(nn.Module):
    def __init__(self, model, class_count_dict, feature_size=512):

        super(ConsistencyAware, self).__init__() 

        self.features =  nn.Sequential(*list(model.children())[:-2])
        self.pool = nn.AvgPool2d(kernel_size=7, stride=7)

        # #self.num_ftrs = 2048 * 1 * 1
        self.num_ftrs = model.fc.in_features

        self.levels = ['order', 'family', 'genus', 'species']
        
        # Create 4 independent SCAD modules (one for each granularity)
        self.scad_modules = nn.ModuleDict({
            level: SCAD(self.num_ftrs) for level in self.levels
        })
        
        ## for each granularity, create a classifier that takes all the scad features from its own granularity plus the features from all other
        classifier_input_dim = self.num_ftrs * (1 + len(self.levels))
  
        self.classifiers = nn.ModuleDict({
            'order': nn.Linear(classifier_input_dim, class_count_dict['order']),
            'family': nn.Linear(classifier_input_dim, class_count_dict['family']),
            'genus': nn.Linear(classifier_input_dim, class_count_dict['genus']),
            'species': nn.Linear(classifier_input_dim, class_count_dict['species'])
        })
        
        self.class_count_dict = class_count_dict
     
    def forward(self, x):
        x = self.features(x)

        f_k_dict = {}
        for level in self.levels:
            f_k_spatial = self.scad_modules[level](x)       # (B, C, H, W)
            f_k_flat = self.pool(f_k_spatial).flatten(1)    # (B, C)
            f_k_dict[level] = f_k_flat

        predictions = {}
        
        # Create a list of all detached features: [\Gamma(f_1), \Gamma(f_2), ...]
        detached_features = [f_k_dict[level].detach() for level in self.levels]
        
        for level in self.levels:
            # f_k, active level's feature, is not detached
            current_f_k = f_k_dict[level]
            
            # concat(f_k, \Gamma(f_1), ..., \Gamma(f_K))
            concat_input = torch.cat([current_f_k] + detached_features, dim=1)
            
            # y_k = G_k(...)
            predictions[level] = self.classifiers[level](concat_input)

        return predictions


import torch
import torch.nn as nn
import torch.nn.functional as F

class CAFL(nn.Module):
    def __init__(self, hierarchy_matrices, sample_counts, theta=0.9, cb_beta=0.9999):
        """
        hierarchy_matrices: List of binary tensors [H_1, H_2, H_3] mapping levels.
                            H_k shape: (num_classes_parent, num_classes_child)
                            H_k[j, i] = 1 if i is a child of j, else 0.
        sample_counts:      List of lists/tensors containing training sample counts for each class 
                            at each level (used for Eq. 8 Class-Balanced weight).
        theta:              Hyperparameter for deduction smoothing (Eq. 10).
        cb_beta:               Hyperparameter for class-balanced weight (Eq. 8).
        """
        super(CAFL, self).__init__()
        self.theta = theta
        
        self.K = len(sample_counts) # Number of granularity levels
        
        # 1. Calculate Class-Balanced Weights (Eq. 8)
        # \omega_j = (1 - \beta) / (1 - \beta^{N_j})
        self.cb_weights = nn.ParameterList()
        for counts in sample_counts:
            counts_tensor = torch.tensor(counts, dtype=torch.float32)
            counts_tensor = counts_tensor.clamp_min(1)
            weights = (1.0 - cb_beta) / (1.0 - torch.pow(cb_beta, counts_tensor))
            # Normalize weights so they sum to the number of classes (standard practice)
            weights = weights / torch.sum(weights) * len(counts)
            self.cb_weights.append(nn.Parameter(weights, requires_grad=False))
            
        # 2. Build Hierarchy & Transition Matrices
        self.H_matrices = nn.ParameterList()   # For Backward Induction
        self.M_matrices = nn.ParameterList()   # For Forward Deduction
        
        for H in hierarchy_matrices:
            self.H_matrices.append(nn.Parameter(H.float(), requires_grad=False))
            
            # Build the Smooth Deduction Matrix (Eq. 10)
            C_child = H.size(1)
            # N_j is the number of valid children for parent j
            N_j = H.sum(dim=1, keepdim=True) 
            
            M = torch.zeros_like(H, dtype=torch.float32)
            # if i \in Child(j): \alpha / N_j
            M[H == 1] = (self.theta / N_j).expand_as(M)[H == 1]
            # otherwise: (1 - \alpha) / (Total_Children - N_j)
            M[H == 0] = ((1.0 - self.theta) / (C_child - N_j)).expand_as(M)[H == 0]
            
            self.M_matrices.append(nn.Parameter(M, requires_grad=False))

    def forward(self, logits_list):
        """
        logits_list: List of logits from coarse to fine [Order, Family, Genus, Species]
        """
        # Convert all raw logits to probabilities
        P_list = [F.softmax(logits, dim=-1) for logits in logits_list]
        
        cafl_in_loss = 0.0
        cafl_de_loss = 0.0
        
        # ---------------------------------------------------------
        # 1. Backward Induction CAFL_in (Eq. 6, 7, 8)
        # ---------------------------------------------------------
        # For k = 1 to K-1
        for k in range(self.K - 1):
            P_parent = P_list[k]
            P_child = P_list[k+1]
            H = self.H_matrices[k]
            
            # Eq 6: Sum child probabilities to get induced parent probabilities
            # Matrix multiplication handles the summation instantly for the whole batch
            P_induced = P_child @ H.T
            
            # Eq 8: - \sum \omega_j * y^{in} * log(y)
            log_P_parent = F.log_softmax(logits_list[k], dim=-1)
            loss_in = - (self.cb_weights[k] * P_induced * log_P_parent).sum(dim=-1).mean()
            cafl_in_loss += loss_in
            
        cafl_in_loss = cafl_in_loss / (self.K - 1)
        
        # ---------------------------------------------------------
        # 2. Forward Deduction CAFL_de (Eq. 9, 10)
        # ---------------------------------------------------------
        # For k = 2 to K (Iterating over children)
        for k in range(1, self.K):
            P_parent = P_list[k-1]
            P_child = P_list[k]
            M = self.M_matrices[k-1]
            
            # Eq 10: Smooth transition from parent to child
            P_deduced = P_parent @ M
            
            # Eq 9: - \sum \omega_j * y^{de} * log(y)
            log_P_child = F.log_softmax(logits_list[k], dim=-1)
            loss_de = - (self.cb_weights[k] * P_deduced * log_P_child).sum(dim=-1).mean()
            cafl_de_loss += loss_de
            
        cafl_de_loss = cafl_de_loss / (self.K - 1) # Note: K-1 steps of deduction
        
        return cafl_in_loss, cafl_de_loss