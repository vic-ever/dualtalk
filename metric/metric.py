import os
import numpy as np
from scipy import linalg
from sklearn.cluster import KMeans
from tqdm import tqdm
import json
import argparse


def calculate_activation_statistics(activations):
    mu = np.mean(activations, axis=0)
    cov = np.cov(activations, rowvar=False)
    return mu, cov

def calculate_frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
    mu1 = np.atleast_1d(mu1)
    mu2 = np.atleast_1d(mu2)

    sigma1 = np.atleast_2d(sigma1)
    sigma2 = np.atleast_2d(sigma2)

    assert mu1.shape == mu2.shape, \
        'Training and test mean vectors have different lengths'
    assert sigma1.shape == sigma2.shape, \
        'Training and test covariances have different dimensions'

    diff = mu1 - mu2

    # Product might be almost singular
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if not np.isfinite(covmean).all():
        msg = ('fid calculation produces singular product; '
               'adding %s to diagonal of cov estimates') % eps
        print(msg)
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))

    # Numerical error might give slight imaginary component
    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            m = np.max(np.abs(covmean.imag))
            raise ValueError('Imaginary component {}'.format(m))
        covmean = covmean.real

    tr_covmean = np.trace(covmean)

    return (diff.dot(diff) + np.trace(sigma1)
            + np.trace(sigma2) - 2 * tr_covmean)

def calcuate_sid(gt, pred, k):
    # gt: list of [seq_len, dim]
    # pred: list of [seq_len, dim]

    # merge_gt = np.concatenate(gt, axis=0)
    merge_gt = gt
    # run kmeans on gt
    kmeans_gt = KMeans(n_clusters=k, random_state=0, n_init='auto').fit(merge_gt)
    # run kmeans on pred

    kmeans_pred = kmeans_gt.predict(pred)
    # compute histogram
    hist_cnt = [0] * k
    for i in range(len(kmeans_pred)):
        hist_cnt[kmeans_pred[i]] += 1
    hist_cnt = np.array(hist_cnt)
    hist_cnt = hist_cnt / np.sum(hist_cnt)
    # compute entropy
    entropy = 0
    eps = 1e-6
    for i in range(k):
        entropy += hist_cnt[i] * np.log2(hist_cnt[i]+eps)
    return -entropy


def main():
    parser = argparse.ArgumentParser(description='DualTalk Metric Evaluation')
    parser.add_argument("--pred_path", type=str, default="./result_DualTalk/", help='path to the prediction results (.npy files)')
    parser.add_argument("--gt_path", type=str, default="./data/test/", help='path to the ground truth data (.npz files)')
    parser.add_argument("--output_path", type=str, default="./metric/", help='path to save the metric results')
    parser.add_argument("--save_name", type=str, default="metric_dualtalk.json", help='output filename')
    args = parser.parse_args()
    
    pre_path = args.pred_path
    gt_path = args.gt_path
    save_path = args.output_path
    save_name = args.save_name
    
    os.makedirs(save_path, exist_ok=True)
    
    if not os.path.exists(pre_path):
        raise FileNotFoundError(f"Prediction path not found: {pre_path}")
    if not os.path.exists(gt_path):
        raise FileNotFoundError(f"Ground truth path not found: {gt_path}")

    fid_exp_list = []
    fid_jaw_list = []
    fid_pose_list = []
    p_fid_exp_list = []
    p_fid_jaw_list = []
    p_fid_pose_list = []
    mse_exp_list = []
    mse_jaw_list = []
    mse_pose_list = []
    sid_exp_list = []
    sid_jaw_list = []
    sid_pose_list = []
    rpcc_exp_list = []
    rpcc_jaw_list = []
    rpcc_pose_list = []

    for file in tqdm(os.listdir(pre_path)):
        if file.endswith(".npy"):
            pre = np.load(os.path.join(pre_path, file))
            if pre.shape[1] != 56:
                print(f"Warning: {file} has shape {pre.shape}, expected [frames, 56]. Skipping...")
                continue
            
            gt_file = file.replace(".npy", ".npz")
            gt_file_path = os.path.join(gt_path, gt_file)
            if not os.path.exists(gt_file_path):
                print(f"Warning: GT file not found: {gt_file_path}. Skipping...")
                continue
            gt = np.load(gt_file_path)
            
            if file.endswith("speaker1.npy"):
                anthor_gt_file = file.replace("speaker1.npy", "speaker2.npz")
            else:
                anthor_gt_file = file.replace("speaker2.npy", "speaker1.npz")
            anthor_gt_path = os.path.join(gt_path, anthor_gt_file)
            if not os.path.exists(anthor_gt_path):
                print(f"Warning: Other speaker GT file not found: {anthor_gt_path}. Skipping...")
                continue
            anthor_gt = np.load(anthor_gt_path)
            anthor_gt_exp = anthor_gt["exp"]
            anthor_gt_jaw = anthor_gt["pose"][:,3:]
            anthor_gt_pose = anthor_gt["pose"][:,:3]
            pre_exp = pre[:, :50]
            pre_jaw = pre[:, 50:53]
            pre_pose = pre[:, 53:56]
            gt_exp = gt["exp"]
            gt_jaw = gt["pose"][:,3:]
            gt_pose = gt["pose"][:,:3]
            min_len = min(pre.shape[0], gt_exp.shape[0], gt_jaw.shape[0], gt_pose.shape[0], anthor_gt_exp.shape[0], anthor_gt_jaw.shape[0], anthor_gt_pose.shape[0])
            pre_exp = pre_exp[:min_len]
            pre_jaw = pre_jaw[:min_len]
            pre_pose = pre_pose[:min_len]
            gt_exp = gt_exp[:min_len]
            gt_jaw = gt_jaw[:min_len]
            gt_pose = gt_pose[:min_len]
            anthor_gt_exp = anthor_gt_exp[:min_len]
            anthor_gt_jaw = anthor_gt_jaw[:min_len]
            anthor_gt_pose = anthor_gt_pose[:min_len]

            mu1, sigma1 = calculate_activation_statistics(pre_exp)
            mu2, sigma2 = calculate_activation_statistics(gt_exp)
            fid_exp = calculate_frechet_distance(mu1, sigma1, mu2, sigma2)
            mu1, sigma1 = calculate_activation_statistics(pre_jaw)
            mu2, sigma2 = calculate_activation_statistics(gt_jaw)
            fid_jaw = calculate_frechet_distance(mu1, sigma1, mu2, sigma2)
            mu1, sigma1 = calculate_activation_statistics(pre_pose)
            mu2, sigma2 = calculate_activation_statistics(gt_pose)
            fid_pose = calculate_frechet_distance(mu1, sigma1, mu2, sigma2)
            fid_exp_list.append(fid_exp)
            fid_jaw_list.append(fid_jaw)
            fid_pose_list.append(fid_pose)

            gt_mu2, gt_cov2  = calculate_activation_statistics(np.concatenate([anthor_gt_exp, gt_exp], axis=-1))
            mu2, cov2 = calculate_activation_statistics(np.concatenate([anthor_gt_exp, pre_exp], axis=-1))
            fid2_exp = calculate_frechet_distance(gt_mu2, gt_cov2, mu2, cov2)
            gt_mu2, gt_cov2  = calculate_activation_statistics(np.concatenate([anthor_gt_jaw, gt_jaw], axis=-1))
            mu2, cov2 = calculate_activation_statistics(np.concatenate([anthor_gt_jaw, pre_jaw], axis=-1))
            fid2_jaw = calculate_frechet_distance(gt_mu2, gt_cov2, mu2, cov2)
            gt_mu2, gt_cov2  = calculate_activation_statistics(np.concatenate([anthor_gt_pose, gt_pose], axis=-1))
            mu2, cov2 = calculate_activation_statistics(np.concatenate([anthor_gt_pose, pre_pose], axis=-1))
            fid2_pose = calculate_frechet_distance(gt_mu2, gt_cov2, mu2, cov2)
            p_fid_exp_list.append(fid2_exp)
            p_fid_jaw_list.append(fid2_jaw)
            p_fid_pose_list.append(fid2_pose)

            mse_exp = np.mean((pre_exp - gt_exp)**2)
            mse_jaw = np.mean((pre_jaw - gt_jaw)**2)
            mse_pose = np.mean((pre_pose - gt_pose)**2)
            mse_exp_list.append(mse_exp)
            mse_jaw_list.append(mse_jaw)
            mse_pose_list.append(mse_pose)

            sid_exp = calcuate_sid(pre_exp, gt_exp, 40)
            sid_jaw = calcuate_sid(pre_jaw, gt_jaw, 10)
            sid_pose = calcuate_sid(pre_pose, gt_pose, 10)
            sid_exp_list.append(sid_exp)
            sid_jaw_list.append(sid_jaw)
            sid_pose_list.append(sid_pose)

            pcc_xy_exp = np.corrcoef(gt_exp.reshape(-1, ), anthor_gt_exp.reshape(-1, ))[0, 1]
            pcc_xy_jaw = np.corrcoef(gt_jaw.reshape(-1, ), anthor_gt_jaw.reshape(-1, ))[0, 1]
            pcc_xy_pose = np.corrcoef(gt_pose.reshape(-1, ), anthor_gt_pose.reshape(-1, ))[0, 1]
            pcc_xypred_exp = np.corrcoef(pre_exp.reshape(-1, ), anthor_gt_exp.reshape(-1, ))[0, 1]
            pcc_xypred_jaw = np.corrcoef(pre_jaw.reshape(-1, ), anthor_gt_jaw.reshape(-1, ))[0, 1]
            pcc_xypred_pose = np.corrcoef(pre_pose.reshape(-1, ), anthor_gt_pose.reshape(-1, ))[0, 1]
            rpcc_exp_list.append(abs(pcc_xy_exp-pcc_xypred_exp))
            rpcc_jaw_list.append(abs(pcc_xy_jaw-pcc_xypred_jaw))
            rpcc_pose_list.append(abs(pcc_xy_pose-pcc_xypred_pose))

    print("fid_exp: ", np.mean(fid_exp_list))
    print("fid_jaw: ", np.mean(fid_jaw_list))
    print("fid_pose: ", np.mean(fid_pose_list))
    print("p_fid_exp: ", np.mean(p_fid_exp_list))
    print("p_fid_jaw: ", np.mean(p_fid_jaw_list))
    print("p_fid_pose: ", np.mean(p_fid_pose_list))
    print("mse_exp: ", np.mean(mse_exp_list))
    print("mse_jaw: ", np.mean(mse_jaw_list))
    print("mse_pose: ", np.mean(mse_pose_list))
    print("sid_exp: ", np.mean(sid_exp_list))
    print("sid_jaw: ", np.mean(sid_jaw_list))
    print("sid_pose: ", np.mean(sid_pose_list))
    print("rpcc_exp: ", np.mean(rpcc_exp_list))
    print("rpcc_jaw: ", np.mean(rpcc_jaw_list))
    print("rpcc_pose: ", np.mean(rpcc_pose_list))

    result = {
        "fid_exp": str(np.mean(fid_exp_list)),
        "fid_jaw": str(np.mean(fid_jaw_list)),
        "fid_pose": str(np.mean(fid_pose_list)),
        "p_fid_exp": str(np.mean(p_fid_exp_list)),
        "p_fid_jaw": str(np.mean(p_fid_jaw_list)),
        "p_fid_pose": str(np.mean(p_fid_pose_list)),
        "mse_exp": str(np.mean(mse_exp_list)),
        "mse_jaw": str(np.mean(mse_jaw_list)),
        "mse_pose": str(np.mean(mse_pose_list)),
        "sid_exp": str(np.mean(sid_exp_list)),
        "sid_jaw": str(np.mean(sid_jaw_list)),
        "sid_pose": str(np.mean(sid_pose_list)),
        "rpcc_exp": str(np.mean(rpcc_exp_list)),
        "rpcc_jaw": str(np.mean(rpcc_jaw_list)),
        "rpcc_pose": str(np.mean(rpcc_pose_list)),
    }

    with open(os.path.join(save_path, save_name), "w") as f:
        json.dump(result, f)


if __name__ == "__main__":
    main()
