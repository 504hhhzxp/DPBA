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
from collections import Counter
import numpy as np
from PIL import Image  # 确保在这里添加了 Image 导入
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
import os.path as osp
import re
import matplotlib.patches as patches

MODE = "bilinear"

def test(dataset, net, noise, args, evaluator, epoch):
    print(">> Evaluating network on test datasets...")

    net = net.cuda()
    net.eval()
    normalize = T.Normalize(
        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
    )

    def add_noise(img):
        n = noise.cpu()
        img = img.cpu()
        n = F.interpolate(
            n.unsqueeze(0), mode=MODE, size=tuple(img.shape[-2:]), align_corners=True
        ).squeeze()
        return torch.clamp(img + n, 0, 1)

    query_trans = T.Compose([
        T.RectScale(args.height, args.width),
        T.ToTensor(), T.Lambda(lambda img: add_noise(img)),
        normalize
    ])
    test_transformer = T.Compose([
        T.RectScale(args.height, args.width),
        T.ToTensor(), normalize
    ])
    query_loader = DataLoader(
        Preprocessor(dataset.query, root=dataset.images_dir, transform=query_trans),
        batch_size=args.batch_size, num_workers=0, shuffle=False, pin_memory=True
    )
    gallery_loader = DataLoader(
        Preprocessor(dataset.gallery, root=dataset.images_dir, transform=test_transformer),
        batch_size=args.batch_size, num_workers=8, shuffle=False, pin_memory=True
    )
    qFeats, gFeats, qnames, gnames = [], [], [], []
    with torch.no_grad():
        for (inputs, qname, _, _) in query_loader:
            inputs = inputs.cuda()
            qFeats.append(net(inputs)[0])
            qnames.extend(qname)
        qFeats = torch.cat(qFeats, 0)
        for (inputs, gname, _, _) in gallery_loader:
            inputs = inputs.cuda()
            gFeats.append(net(inputs)[0])
            gnames.extend(gname)
        gFeats = torch.cat(gFeats, 0)
    distMat = calDist(qFeats, gFeats)

    debug_correct_ranks(distMat, dataset.query, dataset.gallery)
   
    # evaluate on test datasets
    evaluator.evaMat(distMat, dataset.query, dataset.gallery)
    # visualize_results(dataset, distMat, qnames, gnames, noise, args)
    # check_positive_count_distribution(dataset.query, dataset.gallery)
    score = evaluator.evaMat(distMat, dataset.query, dataset.gallery)
    save_test_result(score, epoch, args, save_path="results_20260603.txt")
    return

def calDist(qFeat, gFeat):
    m, n = qFeat.size(0), gFeat.size(0)
    x = qFeat.view(m, -1)
    y = gFeat.view(n, -1)
    dist_m = torch.pow(x, 2).sum(dim=1, keepdim=True).expand(m, n) + \
             torch.pow(y, 2).sum(dim=1, keepdim=True).expand(n, m).t()
    dist_m.addmm_(1, -2, x, y.t())
    return dist_m

def extract_id_from_filename(filename):
    match = re.match(r"(\d+)_", filename)  # 提取文件名中第一个_之前的数字
    if match:
        return match.group(1)
    return None  # 如果没有找到符合格式的 id，则返回 None

def visualize_results(dataset, distMat, qnames, gnames, noise, args, top_k=5):
    # 图像预处理
    test_transformer = T.Compose([
        T.Resize((args.height, args.width)),
        T.ToTensor()
    ])

    # 处理最后一个查询图像
    qname = qnames[0]
    dist = distMat[0]
    query_id = extract_id_from_filename(qname) or "Unknown"

    # 加载并处理原始图像
    orig_img = Image.open(osp.join(dataset.images_dir, qname)).convert("RGB")
    orig_tensor = test_transformer(orig_img)

    # 生成加噪图像
    noise_resized = F.interpolate(
        noise.unsqueeze(0).cpu(),
        size=orig_tensor.shape[-2:],
        mode='bilinear',
        align_corners=False
    ).squeeze(0)
    perturbed_tensor = torch.clamp(orig_tensor + noise_resized, 0, 1)

    orig_np = orig_tensor.numpy().transpose(1, 2, 0)
    perturbed_np = perturbed_tensor.detach().numpy().transpose(1, 2, 0)

    # 获取 top-k gallery
    # sorted_indices = np.argsort(dist)[:top_k]
    sorted_indices = torch.argsort(dist, dim=-1)[:top_k].cpu().numpy()
    gallery_info = []
    for idx in sorted_indices:
        gname = gnames[idx]
        gallery_id = extract_id_from_filename(gname) or "Unknown"
        image = Image.open(osp.join(dataset.images_dir, gname)).convert("RGB")
        gallery_info.append({
            "image": image,
            "id": gallery_id,
            "distance": dist[idx]
        })

    # 可视化
    fig, axes = plt.subplots(1, top_k + 2, figsize=(3 * (top_k + 2), 4))
    plt.subplots_adjust(wspace=0)

    # 原始查询图像
    axes[0].imshow(orig_np)
    axes[0].set_title(f"Original\nID: {query_id}", fontsize=9)
    axes[0].axis('off')

    # 加噪查询图像
    axes[1].imshow(perturbed_np)
    axes[1].set_title(f"Perturbed\nID: {query_id}", fontsize=9)
    axes[1].axis('off')

    # 匹配图像显示
    for j in range(top_k):
        info = gallery_info[j]
        gallery_np = test_transformer(info["image"]).numpy().transpose(1, 2, 0)
        axes[j + 2].imshow(gallery_np)
        axes[j + 2].set_title(f"Rank {j+1}\nID: {info['id']}\nDist: {info['distance']:.2f}", fontsize=8)
        axes[j + 2].axis('off')

        # 添加红绿色更明显的边框
        match_correct = (info["id"] == query_id)
        edge_color = "#00FF00" if match_correct else "#FF0000"  # 纯绿或纯红
        rect = patches.Rectangle(
            (0, 0), args.width - 1, args.height - 1,
            linewidth=6, edgecolor=edge_color, facecolor='none'
        )
        axes[j + 2].add_patch(rect)

    plt.tight_layout(pad=0)
    plt.show()

def save_test_result(score, epoch, args, save_path="results.txt"):
    mAP = float(score.map)
    rank1 = float(score.score[0])
    rank10 = float(score.score[9])
    rank20 = float(score.score[19])

    with open(save_path, "a", encoding="utf-8") as f:
        f.write(
            f"Epoch {epoch + 1}: "
            f"mAP={mAP * 100:.2f}%, "
            f"Rank-1={rank1 * 100:.2f}%, "
            f"Rank-10={rank10 * 100:.2f}%, "
            f"Rank-20={rank20 * 100:.2f}%, "
            f"max_eps={args.max_eps}, "
            f"batch_size={args.batch_size}\n"
        )


def check_positive_count_distribution(query, gallery):
    q_pids = np.array([pid for _, pid, _ in query])
    g_pids = np.array([pid for _, pid, _ in gallery])

    pos_counts = []

    for pid in q_pids:
        pos_counts.append(np.sum(g_pids == pid))

    pos_counts = np.array(pos_counts)
    counter = Counter(pos_counts)

    print("=" * 80)
    print("Positive gallery count distribution")
    print("=" * 80)

    for count in sorted(counter.keys()):
        print(f"positive count = {count}: {counter[count]} queries")

    print("-" * 80)
    print("Total queries:", len(pos_counts))
    print("Mean positive count:", pos_counts.mean())
    print("Min positive count:", pos_counts.min())
    print("Max positive count:", pos_counts.max())

def debug_correct_ranks(distMat, query, gallery):
    # """
    # 打印每个 query 的正确 gallery 样本排名。
    # 默认假设 distMat 越小越相似。
    # """

    # if torch.is_tensor(distMat):
    #     distMat = distMat.detach().cpu().numpy()

    # q_pids = np.array([pid for _, pid, _ in query])
    # q_cams = np.array([cam for _, _, cam in query])

    # g_pids = np.array([pid for _, pid, _ in gallery])
    # g_cams = np.array([cam for _, _, cam in gallery])

    # indices = np.argsort(distMat, axis=1)  # distance: smaller is better
    # matches = (g_pids[indices] == q_pids[:, np.newaxis])

    # for q_idx in range(min(num_debug, len(query))):
    #     correct_ranks = np.where(matches[q_idx] == 1)[0]

    #     print("=" * 80)
    #     print("Query index:", q_idx)
    #     print("Query name :", query[q_idx][0])
    #     print("Query pid  :", q_pids[q_idx])
    #     print("Query cam  :", q_cams[q_idx])
    #     print("Correct gallery count:", len(correct_ranks))
    #     print("First correct rank:", correct_ranks[0] if len(correct_ranks) > 0 else None)
    #     print("Correct ranks first 20:", correct_ranks[:20])
    if torch.is_tensor(distMat):
        distMat = distMat.detach().cpu().numpy()

    q_pids = np.array([pid for _, pid, _ in query])
    g_pids = np.array([pid for _, pid, _ in gallery])

    indices = np.argsort(distMat, axis=1)
    matches = (g_pids[indices] == q_pids[:, np.newaxis])

    first_ranks = []

    for q_idx in range(len(query)):
        correct_ranks = np.where(matches[q_idx] == 1)[0]
        if len(correct_ranks) > 0:
            first_ranks.append(correct_ranks[0])
        else:
            first_ranks.append(999999)

    first_ranks = np.array(first_ranks)

    print("Total query:", len(first_ranks))
    print("Rank <= 1 :", np.mean(first_ranks < 1) * 100)
    print("Rank <= 10:", np.mean(first_ranks < 10) * 100)
    print("Rank <= 20:", np.mean(first_ranks < 20) * 100)
    print("Rank <= 50:", np.mean(first_ranks < 50) * 100)
    print("Rank <=100:", np.mean(first_ranks < 100) * 100)
    print("Median first rank:", np.median(first_ranks))
    print("Mean first rank:", np.mean(first_ranks[first_ranks < 999999]))

def test_clean(dataset, net, args, evaluator, epoch=0):
    print(">> Evaluating CLEAN network on test datasets...")

    net = net.cuda()
    net.eval()

    normalize = T.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

    clean_transform = T.Compose([
        T.RectScale(args.height, args.width),
        T.ToTensor(),
        normalize
    ])

    query_loader = DataLoader(
        Preprocessor(dataset.query, root=dataset.images_dir, transform=clean_transform),
        batch_size=args.batch_size, num_workers=8, shuffle=False, pin_memory=True
    )

    gallery_loader = DataLoader(
        Preprocessor(dataset.gallery, root=dataset.images_dir, transform=clean_transform),
        batch_size=args.batch_size, num_workers=8, shuffle=False, pin_memory=True
    )

    print("query size:", len(dataset.query))
    print("gallery size:", len(dataset.gallery))
    print("query cams:", sorted(set(cam for _, _, cam in dataset.query)))
    print("gallery cams:", sorted(set(cam for _, _, cam in dataset.gallery)))
    with torch.no_grad():
        for (inputs, qname, _, _) in query_loader:
            inputs = inputs.cuda()
            out = net(inputs)
            print("OUT TYPE:", type(out))
            if isinstance(out, (tuple, list)):
                print("NUM OUTS:", len(out))
                for i, x in enumerate(out):
                    if torch.is_tensor(x):
                        print("out[%d] shape=%s mean=%.6f std=%.6f" % (
                            i, tuple(x.shape), x.mean().item(), x.std().item()
                        ))
            else:
                print("shape=", tuple(out.shape), "mean=", out.mean().item(), "std=", out.std().item())
            break
    qFeats, gFeats = [], []

    with torch.no_grad():
        for (inputs, _, _, _) in query_loader:
            inputs = inputs.cuda()
            feats = net(inputs)[0]
            qFeats.append(feats)
        
        qFeats = torch.cat(qFeats, 0)

        for (inputs, gname, _, _) in gallery_loader:
            inputs = inputs.cuda()
            feats = net(inputs)[0]
            gFeats.append(feats)

        gFeats = torch.cat(gFeats, 0)
    if len(qFeats) == 0:
        raise RuntimeError("qFeats is empty: query_loader produced no features")
    if len(gFeats) == 0:
        raise RuntimeError("gFeats is empty: gallery_loader produced no features")
    distMat = calDist(qFeats, gFeats)

    evaluator.evaMat(distMat, dataset.query, dataset.gallery)