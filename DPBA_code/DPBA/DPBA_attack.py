import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from itertools import chain
import time
import faiss
import numpy as np
import torchvision.transforms as T
import math
import os    
import os.path as osp
import argparse
import sys
import torch
from torch.utils.data import DataLoader
from reid import models
from torch.nn import functional as F
from reid import datasets
from MI_SGD import MI_SGD,keepGradUpdate
from test import test
from utils import get_data,calDist
from reid.utils.data import transforms as T
from torchvision.transforms import Resize
from reid.utils.data.preprocessor import Preprocessor
from reid.evaluators import Evaluator
from torch.optim.optimizer import Optimizer, required
import random
import numpy as np
import math
from reid.evaluators import extract_features
from reid.utils.meters import AverageMeter
import torchvision
import faiss
from torchvision import transforms
import time
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from itertools import chain
import time
import faiss
import numpy as np
import torchvision.transforms as T
import math
from torchvision.transforms import functional as TF
from kornia import augmentation as K

# =============================================================================
# SECTION 0: 生成中间模态所需的模块定义
# =============================================================================
def stripe_mid(rgb, ir, num_stripes=8):

    # random RGB channel
    c = torch.randint(0, 3, (1,)).item()
    vis = rgb[:, c:c+1]

    # 3 channel
    vis = vis.repeat(1, 3, 1, 1)

    if ir.shape[1] == 1:
        ir = ir.repeat(1, 3, 1, 1)

    B, C, H, W = rgb.shape

    stripe_h = H // num_stripes

    mid = torch.empty_like(rgb)

    for k in range(num_stripes):

        y1 = k * stripe_h

        if k == num_stripes - 1:
            y2 = H
        else:
            y2 = (k + 1) * stripe_h

        mask = torch.rand(B, 1, 1, 1, device=rgb.device) > 0.5

        mid[:, :, y1:y2, :] = torch.where(
            mask,
            vis[:, :, y1:y2, :],
            ir[:, :, y1:y2, :]
        )

    return mid

def random_stripe_mask(x, num_stripes=8, drop_prob=0.15):
    _, _, H, W = x.shape
    mask = torch.ones(1, 1, H, W,device=x.device)
    stripe_h = H // num_stripes
    for k in range(num_stripes):
        if torch.rand(1).item() < drop_prob:
            y1 = k * stripe_h
            y2 = H if k == num_stripes - 1 else (k + 1) * stripe_h
            mask[:, :, y1:y2, :] = 0
    return mask
# =============================================================================
# SECTION 1: UDA方法所需的模块定义 (包含所有优化所需的新模块)
# =============================================================================

# 1.1 特征解耦模块 (保持不变)
class FeatureDecoupler(nn.Module):
    def __init__(self, input_dim, id_dim, modality_dim):
        super(FeatureDecoupler, self).__init__()
        self.E_inv = nn.Sequential(nn.Linear(input_dim, id_dim), nn.Tanh())
        self.E_spec = nn.Sequential(nn.Linear(input_dim, modality_dim), nn.Tanh())
        self.Decoder = nn.Sequential(
            nn.Linear(id_dim + modality_dim, (input_dim + id_dim + modality_dim) // 2),
            nn.ReLU(inplace=True),
            nn.Linear((input_dim + id_dim + modality_dim) // 2, input_dim)
        )
    def forward(self, F):
        F_inv = self.E_inv(F)
        F_spec = self.E_spec(F)
        F_recon = self.Decoder(torch.cat((F_inv, F_spec), dim=1))
        return F_inv, F_spec, F_recon

# 1.2 正交性损失 (保持不变)
class OrthogonalityLoss(nn.Module):
    def __init__(self):
        super(OrthogonalityLoss, self).__init__()
    def forward(self, F_inv, F_spec):
        dot_product = torch.sum(F_inv * F_spec, dim=1)
        return torch.mean(dot_product**2)

# 1.3 [NEW] 梯度反转层 (GRL)
class GradientReversalLayer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)
    @staticmethod
    def backward(ctx, grad_output):
        return (grad_output.neg() * ctx.alpha), None

# 1.4 [NEW] 用于对抗性分离的模态分类器
class ModalityClassifier(nn.Module):
    def __init__(self, input_dim):
        super(ModalityClassifier, self).__init__()
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, input_dim // 2),
            nn.ReLU(),
            nn.Linear(input_dim // 2, 1)
        )
    def forward(self, x):
        return self.classifier(x)

def mis_loss(anchor, positive, negative, temperature=0.05):
    """
    Margin Inversion Similarity Loss

    anchor: 对抗样本特征 [B, D]
    positive: 正样本中心 [B, D]
    negative: 负样本中心 [B, D]
    temperature: 控制软边界的热度参数

    返回:
        scalar 损失值
    """
    anchor = F.normalize(anchor, dim=1)
    positive = F.normalize(positive, dim=1)
    negative = F.normalize(negative, dim=1)

    sim_pos = F.cosine_similarity(anchor, positive, dim=1)  # [B]
    sim_neg = F.cosine_similarity(anchor, negative, dim=1)  # [B]

    logits = (sim_pos - sim_neg) / temperature
    loss = torch.log1p(torch.exp(logits)).mean()  # log(1 + e^x)

    return loss
def ds_loss(f_adv, f_clean, neg_centroid, margin=0.2):
    f_adv = F.normalize(f_adv, dim=1)
    f_clean = F.normalize(f_clean.detach(), dim=1)
    neg_centroid = F.normalize(neg_centroid.detach(), dim=1)

    sim_clean = (f_adv * f_clean).sum(dim=1)
    sim_neg = (f_adv * neg_centroid).sum(dim=1)

    # 要求错误中心相似度至少比 clean identity 高 margin
    return F.relu(sim_clean - sim_neg + margin).mean()
def bd_loss(f_adv, f_clean):
    f_adv = F.normalize(f_adv, dim=1)
    f_clean = F.normalize(f_clean.detach(), dim=1)

    sim = (f_adv * f_clean).sum(dim=1)

    # minimize similarity
    return sim.mean()
def cma_loss(f_rgb_adv, f_ir_pos, f_ir_neg, T=0.05):
    f_rgb_adv=F.normalize(f_rgb_adv,dim=1)
    f_ir_pos=F.normalize(f_ir_pos,dim=1)
    f_ir_neg=F.normalize(f_ir_neg,dim=1)
    pos=torch.sum(f_rgb_adv*f_ir_pos, dim=1)
    neg=torch.sum(f_rgb_adv*f_ir_neg, dim=1)
    logits=(neg-pos)/T
    return torch.log1p(torch.exp(logits)).mean()
# 1.5 [NEW] 余弦相似度损失
class CosineSimilarityLoss(nn.Module):
    def __init__(self, eps=1e-8):
        super(CosineSimilarityLoss, self).__init__()
        self.eps = eps
    def forward(self, x1, x2):
        x1_n, x2_n = x1.norm(dim=1)[:, None], x2.norm(dim=1)[:, None]
        x1_norm = x1 / torch.max(x1_n, self.eps * torch.ones_like(x1_n))
        x2_norm = x2 / torch.max(x2_n, self.eps * torch.ones_like(x2_n))
        cos_sim = torch.sum(x1_norm * x2_norm, dim=1)
        return (1 - cos_sim).mean()

# =============================================================================
# SECTION 2: UDA核心训练函数及辅助函数 (使用优化后的损失)
# =============================================================================
def extract_decoupled_features(model, decoupler, loader, device):
    # (此函数保持不变)
    model.eval()
    decoupler.eval()
    all_id_features = []
    with torch.no_grad():
        for i, (inputs, _, _, _) in enumerate(loader):
            inputs = inputs.to(device)
            features = model(inputs)[0]
            id_features, _, _ = decoupler(features)
            all_id_features.append(id_features.cpu())
            if i % 100 == 0:
                print(f"Extracting decoupled features: Batch {i}/{len(loader)}")
    return torch.cat(all_id_features, 0)

# [OPTIMIZED] 优化后的UDA核心训练函数
def train_uda_optimized_epoch(rgb_loader, ir_loader, net, decoupler, modality_classifier, delta_universal,
                              optimizer_decoupler, optimizer_noise, epoch, id_centroids, normalize, args, device):
    net.eval()
    decoupler.train()
    modality_classifier.train() # 将模态分类器也设为训练模式
    delta_universal.requires_grad = True
    
    # --- 初始化所有损失函数 ---
    criterion_triplet = nn.TripletMarginLoss(margin=0.5)
    criterion_mse = nn.MSELoss()
    criterion_ortho = OrthogonalityLoss()
    criterion_cosine = CosineSimilarityLoss()
    criterion_bce = nn.BCEWithLogitsLoss()

    mean = torch.Tensor(normalize.mean).view(1, 3, 1, 1).to(device)
    std = torch.Tensor(normalize.std).view(1, 3, 1, 1).to(device)
    total_loss_meter = 0.0

    for i, ((rgb_input, _, _, _), (ir_input, _, _, _)) in enumerate(zip(rgb_loader, ir_loader)):
        optimizer_decoupler.zero_grad()
        optimizer_noise.zero_grad()

        rgb_input = rgb_input.to(device)
        ir_input = ir_input.to(device)
        X_mid = stripe_mid(rgb_input, ir_input, num_stripes=8)

        # --- 前向传播 (与之前相同) ---
        with torch.no_grad():
            F_clean_rgb = net((rgb_input - mean) / std)[0]
            F_clean_ir = net((ir_input - mean) / std)[0]
            F_clean_mid = net((X_mid - mean) / std)[0]

        F_inv_clean_rgb, F_spec_clean_rgb, F_recon_clean_rgb = decoupler(F_clean_rgb)
        F_inv_clean_ir, F_spec_clean_ir, F_recon_clean_ir = decoupler(F_clean_ir)
        F_inv_clean_mid, F_spec_clean, F_recon_clean_mid = decoupler(F_clean_mid)

        mask = random_stripe_mask(delta_universal,num_stripes=8,drop_prob=0.5)

        X_adv_rgb = torch.clamp(rgb_input + delta_universal * mask, 0, 1)
        #X_adv_rgb_transformed = transforms(X_adv_rgb)
        F_adv_rgb = net((X_adv_rgb - mean) / std)[0]
        F_inv_adv_rgb, F_spec_adv_rgb, _ = decoupler(F_adv_rgb)

        X_adv_ir = torch.clamp(ir_input + delta_universal * mask, 0, 1)
        #X_adv_ir_transformed = transforms(X_adv_ir)
        F_adv_ir = net((X_adv_ir - mean) / std)[0]
        F_inv_adv_ir, F_spec_adv_ir, _ = decoupler(F_adv_ir)

        X_mid_adv = torch.clamp(X_mid + delta_universal * mask, 0, 1)
        F_adv_mid = net((X_mid_adv - mean) / std)[0]
        F_inv_adv_mid, F_spec_adv_mid, _ = decoupler(F_adv_mid)
        
        # --- 优化后的损失计算 ---
        # 1. 优化后的解耦损失 (L_dec)
        loss_recon = criterion_mse(F_recon_clean_rgb, F_clean_rgb) + criterion_mse(F_recon_clean_ir, F_clean_ir)
        loss_ortho = criterion_ortho(F_inv_clean_rgb, F_spec_clean_rgb) + criterion_ortho(F_inv_clean_ir, F_spec_clean_ir)
        grl_alpha = 1.0
        modality_pred_from_rgb_inv = modality_classifier(GradientReversalLayer.apply(F_inv_clean_rgb, grl_alpha))
        modality_pred_from_ir_inv = modality_classifier(GradientReversalLayer.apply(F_inv_clean_ir, grl_alpha))
        modality_labels_rgb = torch.zeros_like(modality_pred_from_rgb_inv)
        modality_labels_ir = torch.ones_like(modality_pred_from_ir_inv)
        loss_adversarial_sep = criterion_bce(modality_pred_from_rgb_inv, modality_labels_rgb) + \
                               criterion_bce(modality_pred_from_ir_inv, modality_labels_ir)
        L_dec = loss_recon + loss_ortho + args.delta * loss_adversarial_sep

        # 2. 优化后的攻击损失 (L_inv_atk) - 使用硬负样本挖掘
        with torch.no_grad():
            scores_rgb = torch.mm(F_inv_clean_rgb, id_centroids.t())
            scores_ir = torch.mm(F_inv_clean_ir, id_centroids.t())
            scores_mid = torch.mm(F_inv_clean_mid, id_centroids.t())

            true_class_idx_rgb = scores_rgb.argmax(dim=1)
            true_class_idx_ir = scores_ir.argmax(dim=1)
            # 中间模态继承对应原始模态的身份中心
            true_class_idx_mid = scores_mid.argmax(dim=1)
            scores_rgb.scatter_(1, true_class_idx_rgb.unsqueeze(1), float('-inf'))
            scores_ir.scatter_(1, true_class_idx_ir.unsqueeze(1), float('-inf'))
            scores_mid.scatter_(1, true_class_idx_mid.unsqueeze(1), float('-inf'))

            hard_neg_idx_rgb = scores_rgb.argmax(dim=1)
            hard_neg_idx_ir = scores_ir.argmax(dim=1)
            hard_neg_idx_mid = scores_mid.argmax(dim=1)

            pos_rgb = id_centroids[true_class_idx_rgb]
            neg_rgb = id_centroids[hard_neg_idx_rgb]
            pos_ir = id_centroids[true_class_idx_ir]
            neg_ir = id_centroids[hard_neg_idx_ir]
            pos_mid = id_centroids[true_class_idx_mid]
            neg_mid = id_centroids[hard_neg_idx_mid]
                
        L_inv_atk_rgb = mis_loss(F_inv_adv_rgb, pos_rgb, neg_rgb,temperature=0.05)
        L_inv_atk_ir = mis_loss(F_inv_adv_ir, pos_ir, neg_ir,temperature=0.05)
        L_inv_atk_mid = mis_loss(F_inv_adv_mid, pos_mid, neg_mid, temperature=0.05)

        L_inv_atk = L_inv_atk_rgb + L_inv_atk_ir + 0.5 * L_inv_atk_mid


        # 3. 优化后的保留损失 (L_spec_reg) - 使用余弦相似度
        L_spec_reg_rgb = criterion_cosine(F_spec_adv_rgb, F_spec_clean_rgb.detach())
        L_spec_reg_ir = criterion_cosine(F_spec_adv_ir, F_spec_clean_ir.detach())
        L_spec_reg = L_spec_reg_rgb + L_spec_reg_ir
        if (i + 1) % args.print_freq == 0:
            with torch.no_grad():        
                cos_rgb = F.cosine_similarity(F_adv_rgb, F_clean_rgb, dim=1).mean()
                cos_ir = F.cosine_similarity(F_adv_ir, F_clean_ir, dim=1).mean()
                shift_rgb = (F_adv_rgb - F_clean_rgb).norm(dim=1).mean()
                shift_ir = (F_adv_ir - F_clean_ir).norm(dim=1).mean()
                inv_cos_rgb = F.cosine_similarity(F_inv_adv_rgb, F_inv_clean_rgb, dim=1).mean()
                inv_cos_ir = F.cosine_similarity(F_inv_adv_ir, F_inv_clean_ir, dim=1).mean()
                adv_pos = F.cosine_similarity(F_inv_adv_ir, pos_ir, dim=1)
                adv_neg = F.cosine_similarity(F_inv_adv_ir, neg_ir, dim=1)
                eps = args.max_eps / 255.
                sat = (delta_universal.detach().abs() >= 0.99 * eps).float().mean()
            print(f"RGB cos={cos_rgb:.4f}, shift={shift_rgb:.4f}")
            print(f"IR  cos={cos_ir:.4f}, shift={shift_ir:.4f}")
            print(f"INV RGB cos={inv_cos_rgb:.4f}")
            print(f"INV IR  cos={inv_cos_ir:.4f}")
            print(f"pos={adv_pos.mean().item():.4f}, neg={adv_neg.mean().item():.4f}, gap={(adv_pos-adv_neg).mean().item():.4f}")
            print(f"Linf={delta_universal.abs().max().item():.6f}, L2={delta_universal.norm().item():.4f}, SAT={sat.item():.4f}")

        # 4. 最终总损失
        total_loss = L_inv_atk + args.alpha * L_spec_reg + args.beta * L_dec
        
        # --- 反向传播与更新 ---
        total_loss.backward()
        optimizer_decoupler.step()
        optimizer_noise.step()
        
        total_loss_meter += total_loss.item()
        if (i + 1) % args.print_freq == 0:
            print(f"Epoch: [{epoch+1}][{i+1}/{len(rgb_loader)}] | Loss: {total_loss.item():.4f} | Noise l2: {delta_universal.norm():.4f}")
            print({
                "L_inv_atk": L_inv_atk.item(),
                "L_spec_reg": L_spec_reg.item(),
                "L_recon": loss_recon.item(),
                "L_orth": loss_ortho.item(),
            })
    
    avg_loss = total_loss_meter / len(rgb_loader)
    print(f"Epoch {epoch+1} Average Loss: {avg_loss:.4f}")
    return avg_loss, delta_universal

# =============================================================================
# SECTION 3: 主执行流程 (整合版)
# =============================================================================

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Optimized UDA Attack Training')
    # (参数定义与之前相同，增加delta)
    parser.add_argument('--data', type=str, required=True)
    parser.add_argument('-s', '--source', type=str, default='sysu', choices=datasets.names())
    parser.add_argument('-a', '--arch', type=str, default='AGW', choices=models.names())
    parser.add_argument('--batch_size', type=int, default=16, required=True)
    parser.add_argument('--resume', type=str, default='', metavar='PATH')
    parser.add_argument('--split', type=int, default=0)
    parser.add_argument('--epoch', type=int, default=30, help="Epochs for UDA attack training")
    parser.add_argument('--height', type=int, default=256)
    parser.add_argument('--width', type=int, default=128)
    parser.add_argument('--num-instances', type=int, default=8)
    parser.add_argument('--print_freq', type=int, default=10)
    parser.add_argument("--max-eps", default=8, type=int)
    parser.add_argument('--combine-trainval', action='store_true')
    parser.add_argument('--decoupler_lr', type=float, default=0.001, help="Learning rate for decoupler")
    parser.add_argument('--decoupler_epochs', type=int, default=5, help="Epochs for decoupler pre-training")
    parser.add_argument('--id_dim', type=int, default=1024, help="Dimension of ID features")
    parser.add_argument('--modality_dim', type=int, default=1024, help="Dimension of modality features")
    parser.add_argument('--ncentroids', type=int, default=206, help="Number of centroids for K-Means")
    parser.add_argument('--alpha', type=float, default=0.5, help='Weight for L_spec_reg')
    parser.add_argument('--beta', type=float, default=0.2, help='Weight for L_dec')
    parser.add_argument('--delta', type=float, default=0.3, help='Weight for adversarial separation loss in L_dec')
    args = parser.parse_args()
    device = "cuda"

    # --- 1. 数据和模型加载 ---
    sourceSet, targetSet, num_classes, class_tgt, train_step1, train_step3 = \
        get_data(args.source, args.split, args.data, args.height,
                 args.width, args.batch_size, args.num_instances, args.combine_trainval)

    model = models.create(args.arch, pretrained=True, num_classes=num_classes)
    modelTest = models.create(args.arch, pretrained=True, num_classes=class_tgt)
    if args.resume:
        # (模型加载逻辑保持不变)
        checkpoint = torch.load(args.resume, map_location=torch.device('cpu'))
        if 'state_dict' in checkpoint.keys(): checkpoint = checkpoint['state_dict']
        try: model.load_state_dict(checkpoint, strict=False)
        except Exception as e: print(f"Could not load model weights: {e}")
        checkTgt = torch.load(args.resume, map_location=torch.device('cpu'))
        if 'state_dict' in checkTgt.keys(): checkTgt = checkTgt['state_dict']
        try: modelTest.load_state_dict(checkTgt, strict=False)
        except Exception as e: print(f"Could not load test model weights: {e}")
    model.to(device).eval()
    modelTest.to(device).eval()

    # --- 2. 初始化所有模块 ---
    with torch.no_grad():
        dummy_input, _, _, _ = next(iter(train_step1))
        f_dim = model(dummy_input.to(device))[0].shape[1]
    print(f"Detected feature dimension: {f_dim}")
    
    decoupler = FeatureDecoupler(f_dim, args.id_dim, args.modality_dim).to(device)
    modality_classifier = ModalityClassifier(args.id_dim).to(device)
    noise = torch.zeros((1, 3, args.height, args.width), device=device)

    # --- 3. 预训练阶段 (可选但推荐) ---
    # 预训练解耦器和模态分类器
    print("\n" + "="*50 + "\nPHASE 1: Pre-training Decoupler and Modality Classifier\n" + "="*50)
    optimizer_pretrain = optim.Adam(chain(decoupler.parameters(), modality_classifier.parameters()), lr=args.decoupler_lr)
    for epoch in range(args.decoupler_epochs):
        for i, ((rgb_input, _, _, _), (ir_input, _, _, _)) in enumerate(zip(train_step1, train_step3)):
            optimizer_pretrain.zero_grad()
            with torch.no_grad():
                F_clean_rgb = model(rgb_input.to(device))[0]
                F_clean_ir = model(ir_input.to(device))[0]
            # [MODIFIED] 让解耦器可训练
            decoupler.train()
            F_inv_rgb, F_spec_rgb, F_recon_rgb = decoupler(F_clean_rgb)
            F_inv_ir, F_spec_ir, F_recon_ir = decoupler(F_clean_ir)
            
            loss_recon = nn.MSELoss()(F_recon_rgb, F_clean_rgb)+ nn.MSELoss()(F_recon_ir, F_clean_ir)
            loss_ortho = OrthogonalityLoss()(F_inv_rgb, F_spec_rgb)+ OrthogonalityLoss()(F_inv_ir, F_spec_ir)
            pretrain_loss = loss_recon + loss_ortho
            
            pretrain_loss.backward()
            optimizer_pretrain.step()
        print(f"Decoupler Pre-train Epoch {epoch+1}/{args.decoupler_epochs}, Loss: {pretrain_loss.item():.4f}")

    # --- 4. 提取解耦特征并聚类 ---
    print("\n" + "="*50 + "\nPHASE 2: Clustering Decoupled ID-Features\n" + "="*50)
    decoupler.eval()
    all_id_features = extract_decoupled_features(model, decoupler, train_step1, device)
    print("Running K-Means on decoupled ID features...")
    kmeans = faiss.Kmeans(d=args.id_dim, k=args.ncentroids, niter=20, gpu=torch.cuda.is_available())
    kmeans.train(all_id_features.numpy())
    id_centroids = torch.from_numpy(kmeans.centroids).to(device).float()
    print(f"Centroid calculation complete. Shape: {id_centroids.shape}")

    # --- 5. 训练UDA攻击 ---
    print("\n" + "="*50 + "\nPHASE 3: Training Optimized Unified Decoupled Attack (UDA)\n" + "="*50)
    evaluator = Evaluator(modelTest, args.print_freq)
    normalize = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    MAX_EPS = args.max_eps / 255.0

    # 创建两个独立的优化器
    optimizer_noise = MI_SGD([{"params": [noise], "lr": MAX_EPS / 10, "momentum": 1, "sign": True}], max_eps=MAX_EPS)
    optimizer_decoupler = optim.Adam(chain(decoupler.parameters(), modality_classifier.parameters()), lr=args.decoupler_lr)
    
    scheduler_noise = torch.optim.lr_scheduler.ExponentialLR(optimizer_noise, gamma=math.exp(-0.01))
    scheduler_decoupler = torch.optim.lr_scheduler.ExponentialLR(optimizer_decoupler, gamma=math.exp(-0.01))

    save_dir = os.path.join("saved_uaps_para", args.source, args.arch)
    os.makedirs(save_dir, exist_ok=True)

    for epoch in range(args.epoch):
        scheduler_noise.step()
        scheduler_decoupler.step()
        begin_time = time.time()
        
        # 调用优化后的UDA训练函数
        loss, noise = train_uda_optimized_epoch(
            train_step1, train_step3, model, decoupler, modality_classifier, noise, 
            optimizer_decoupler, optimizer_noise,
            epoch, id_centroids, normalize, args, device
        )
        
        print(f"Epoch {epoch+1} training finished in {time.time() - begin_time:.2f}s")
        if (epoch + 1) % 1 == 0:
            test(sourceSet, modelTest, noise.squeeze(0), args, evaluator, epoch)

        # 保存当前 epoch 的 UAP
        uap_path = os.path.join(
            save_dir,
            f"ours_eps{args.max_eps}_epoch{epoch+1}.pt"
        )

        torch.save(
            noise.detach().cpu().clone(),
            uap_path
        )

        print(f"UAP saved to: {uap_path}")
