# projectOne.py
# CIS4930/5930 Project 1: PCA & FLD on Faces

import os, glob, math, random, argparse, pathlib
import numpy as np
import matplotlib.pyplot as plt

from skimage import color, io as skio
from skimage.util import img_as_float32  
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.metrics import accuracy_score
import imageio.v2 as imageio
from scipy.io import loadmat  # for .mat landmark files

from mywarper import warp as piecewise_affine_warp

np.random.seed(42)
random.seed(42)

# ---------- I/O helpers ----------
def list_sorted_images(folder):
    exts = ('*.png','*.jpg','*.jpeg','*.bmp')
    files = []
    for e in exts:
        files.extend(glob.glob(os.path.join(folder, e)))
    return sorted(files)

def list_sorted_landmarks(folder):
    files = []
    files += glob.glob(os.path.join(folder, '*.txt'))
    files += glob.glob(os.path.join(folder, '*.npy'))
    files += glob.glob(os.path.join(folder, '*.mat'))
    return sorted(files)

def _mat_to_68x2(arr, path):
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 1 and a.size == 136:
        a = a.reshape(68, 2)
    elif a.shape == (68, 2):
        pass
    elif a.shape == (2, 68):
        a = a.T
    elif a.shape in [(136, 1), (1, 136)]:
        a = a.reshape(68, 2)
    else:
        raise ValueError(f"Unexpected landmark shape {a.shape} in {path}")
    return a

def load_landmark_file(path):
    """
    Returns float32 landmarks of shape (68, 2) in pixel coords.
    Supports .txt, .npy, .mat (common field names/shapes).
    """
    ext = os.path.splitext(path)[1].lower()

    if ext == '.npy':
        pts = np.load(path).astype(np.float32)

    elif ext == '.txt':
        xs, ys = [], []
        with open(path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.replace(',', ' ').split()
                if len(parts) >= 2:
                    x, y = float(parts[0]), float(parts[1])
                    xs.append(x); ys.append(y)
        pts = np.stack([xs, ys], axis=1).astype(np.float32)

    elif ext == '.mat':
        md = loadmat(path, squeeze_me=True, struct_as_record=False)
        cand = ['pts', 'points', 'landmarks', 'lms']
        pts = None

        for k in cand:
            if k in md:
                try:
                    pts = _mat_to_68x2(md[k], path); break
                except Exception:
                    pass

        if pts is None:
            for v in md.values():
                if hasattr(v, '__dict__'):
                    for k in cand:
                        if hasattr(v, k):
                            try:
                                pts = _mat_to_68x2(getattr(v, k), path); break
                            except Exception:
                                pass
                if pts is not None: break

        if pts is None:
            for v in md.values():
                try:
                    vv = np.asarray(v)
                    if vv.size == 136 or vv.shape == (68,2) or vv.shape == (2,68):
                        pts = _mat_to_68x2(vv, path); break
                except Exception:
                    continue

        if pts is None:
            raise ValueError(f"Could not find 68-point landmarks in {path}")

    else:
        raise ValueError(f"Unsupported landmark extension: {ext}")

    if pts.shape != (68, 2):
        raise ValueError(f"Landmarks in {path} have shape {pts.shape}, expected (68,2).")
    return pts.astype(np.float32)

def load_rgb(path):
    img = skio.imread(path)
    if img.dtype != np.float32:
        img = img_as_float32(img)
    if img.ndim == 2:
        img = np.stack([img,img,img], axis=2)
    return img

def to_value_channel(rgb):
    hsv = color.rgb2hsv(rgb)
    return hsv[...,2]

def from_value_channel(V, like_rgb):
    hsv = color.rgb2hsv(like_rgb)
    hsv[...,2] = np.clip(V, 0.0, 1.0)
    return color.hsv2rgb(hsv)

# ---------- dataset split ----------
def split_train_test(all_img_paths, all_lmk_paths, n_train=800):
    assert len(all_img_paths) == len(all_lmk_paths)
    idx = list(range(len(all_img_paths)))
    train_idx = idx[:n_train]
    test_idx  = idx[n_train:]
    train_imgs = [all_img_paths[i] for i in train_idx]
    test_imgs  = [all_img_paths[i] for i in test_idx]
    train_lmks = [all_lmk_paths[i] for i in train_idx]
    test_lmks  = [all_lmk_paths[i] for i in test_idx]
    return train_imgs, train_lmks, test_imgs, test_lmks

# ---------- stacking helpers ----------
def stack_V(images, target_h=128, target_w=128):
    vecs = []
    for p in images:
        rgb = load_rgb(p)  # guaranteed HxWx3 from load_rgb
        # Avoid shape slicing to keep Pylance happy
        h = int(rgb.shape[0])  # type: ignore[index]
        w = int(rgb.shape[1])  # type: ignore[index]
        if h != target_h or w != target_w:
            from skimage.transform import resize
            rgb = resize(rgb, (target_h, target_w), preserve_range=True, anti_aliasing=True)
        V = to_value_channel(rgb)
        vecs.append(V.reshape(-1))
    return np.stack(vecs, axis=0).astype(np.float32)

def stack_landmarks(landmark_paths):
    arr = []
    for p in landmark_paths:
        pts = load_landmark_file(p)
        arr.append(pts.reshape(-1))
    return np.stack(arr, axis=0).astype(np.float32)

# ---------- PCA wrappers ----------
def fit_pca(X, n_components):
    pca = PCA(n_components=n_components, svd_solver='full', whiten=False)
    Z = pca.fit_transform(X)
    return pca, Z

def project_reconstruct(pca, X, k=None):
    if k is None or k >= pca.components_.shape[0]:
        Z = pca.transform(X)
        Xr = pca.inverse_transform(Z)
        return Xr, Z
    W = pca.components_[:k]
    Xm = X - pca.mean_
    Zk = Xm @ W.T
    Xr = Zk @ W + pca.mean_
    return Xr, Zk

# ---------- metrics ----------
def mse_per_pixel(X, Xr):
    return np.mean((X - Xr)**2)

def landmark_mse(Geom, Geom_r):
    N = Geom.shape[0]
    dif = (Geom - Geom_r).reshape(N, 68, 2)
    return np.mean(np.sum(dif**2, axis=2))

# ---------- plotting ----------
def save_grid(images, out_path, nrow, ncol, title=None):
    plt.figure(figsize=(ncol*1.8, nrow*1.8))
    for i in range(min(len(images), nrow*ncol)):
        plt.subplot(nrow, ncol, i+1)
        plt.axis('off'); plt.imshow(np.clip(images[i],0,1))
    if title: plt.suptitle(title, y=0.98)
    plt.tight_layout(); plt.savefig(out_path, dpi=200, bbox_inches='tight'); plt.close()

def save_gray_grid(images, out_path, nrow, ncol, H, W, title=None):
    plt.figure(figsize=(ncol*1.8, nrow*1.8))
    for i in range(min(len(images), nrow*ncol)):
        plt.subplot(nrow, ncol, i+1)
        plt.axis('off'); plt.imshow(images[i].reshape(H,W), cmap='gray', vmin=0, vmax=1)
    if title: plt.suptitle(title, y=0.98)
    plt.tight_layout(); plt.savefig(out_path, dpi=200, bbox_inches='tight'); plt.close()

def side_by_side_grid(pairs, out_path, H, W, title=None):
    n = len(pairs)
    plt.figure(figsize=(2*2.4, n*2.0))
    for i, (o, r) in enumerate(pairs):
        plt.subplot(n, 2, 2*i+1)
        plt.axis('off'); plt.imshow(o.reshape(H,W), cmap='gray', vmin=0, vmax=1)
        if i==0: plt.title("Original")
        plt.subplot(n, 2, 2*i+2)
        plt.axis('off'); plt.imshow(r.reshape(H,W), cmap='gray', vmin=0, vmax=1)
        if i==0: plt.title("Reconstruction")
    if title: plt.suptitle(title, y=0.99)
    plt.tight_layout(); plt.savefig(out_path, dpi=200, bbox_inches='tight'); plt.close()

# ---------- alignment ----------
def mean_shape(Geom):
    G = Geom.reshape(Geom.shape[0], 68, 2)
    return np.mean(G, axis=0)

def warp_image_to_mean(rgb_img, sc_pts, mean_pts):
    return piecewise_affine_warp(rgb_img, sc_pts, mean_pts)

# ---------- synthesis ----------
def sample_latent(eigvals, n_samp):
    s = np.sqrt(np.maximum(eigvals, 1e-12))
    return np.random.randn(n_samp, len(s)) * s

# ---------- main ----------
def main(args):
    outdir = pathlib.Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    img_paths = list_sorted_images(args.images)
    lmk_paths = list_sorted_landmarks(args.landmarks)
    assert len(img_paths) == 1000 and len(lmk_paths) == 1000, "Expecting 1000 images/landmarks."
    H = W = args.size

    train_imgs, train_lmks, test_imgs, test_lmks = split_train_test(img_paths, lmk_paths, n_train=800)

    # Appearance PCA (no alignment)
    X_train = stack_V(train_imgs, H, W)
    X_test  = stack_V(test_imgs,  H, W)
    pca_app, _ = fit_pca(X_train, n_components=50)

    meanV = pca_app.mean_.reshape(H,W)
    comps = pca_app.components_[:10].reshape(10,H,W)
    mean_show = (meanV - np.min(meanV)) / (np.ptp(meanV) + 1e-8)
    efs_show = [(c - np.min(c)) / (np.ptp(c) + 1e-8) for c in comps]
    save_gray_grid([mean_show], outdir/'appearance_mean.png', 1, 1, H, W, title="Mean V")
    save_gray_grid(efs_show, outdir/'eigenfaces_first10.png', 2, 5, H, W, title="First 10 Eigenfaces")

    Ks = [1,5,10,15,20,25,30,35,40,45,50]
    test_errs, ex_pairs = [], []
    for K in Ks:
        Xr, _ = project_reconstruct(pca_app, X_test, k=K)
        test_errs.append(mse_per_pixel(X_test, Xr))
        if K == 50:
            for i in range(min(10, X_test.shape[0])):
                ex_pairs.append((np.clip(X_test[i],0,1), np.clip(Xr[i],0,1)))
    side_by_side_grid(ex_pairs, outdir/'recon_noalign_10pairs_K50.png', H, W,
                      title="No-alignment PCA: 10 test examples, K=50")
    plt.figure(figsize=(5,4)); plt.plot(Ks, test_errs, marker='o')
    plt.xlabel('Number of eigenfaces K'); plt.ylabel('Avg per-pixel MSE (test)')
    plt.title('Reconstruction error vs K (no alignment)'); plt.grid(True, alpha=0.3)
    plt.savefig(outdir/'error_curve_noalign.png', dpi=200, bbox_inches='tight'); plt.close()

    # Geometry PCA (landmarks)
    G_train = stack_landmarks(train_lmks)
    G_test  = stack_landmarks(test_lmks)
    pca_geo, _ = fit_pca(G_train, n_components=50)

    mean_shape_pts = pca_geo.mean_.reshape(68,2)
    eig_geo = pca_geo.components_[:10].reshape(10,68,2)
    for i in range(10):
        lam = pca_geo.explained_variance_[i]
        delta = eig_geo[i] * math.sqrt(max(lam, 1e-12))
        plus, minus = mean_shape_pts + delta, mean_shape_pts - delta
        def plot_shape(pts, path, title):
            plt.figure(figsize=(3,3))
            plt.scatter(mean_shape_pts[:,0], mean_shape_pts[:,1], s=6, label='mean')
            plt.scatter(pts[:,0], pts[:,1], s=6, label='mean±eig')
            for a,b in zip(mean_shape_pts, pts):
                plt.plot([a[0],b[0]],[a[1],b[1]], linewidth=0.5)
            plt.gca().invert_yaxis(); plt.legend(fontsize=7); plt.title(title)
            plt.tight_layout(); plt.savefig(path, dpi=200); plt.close()
        plot_shape(plus,  outdir/f'eigenwarping_{i+1:02d}_plus.png',  f'eigen-warping {i+1} (+)')
        plot_shape(minus, outdir/f'eigenwarping_{i+1:02d}_minus.png', f'eigen-warping {i+1} (-)')

    geo_errs = []
    for K in Ks:
        Gr, _ = project_reconstruct(pca_geo, G_test, k=K)
        geo_errs.append(landmark_mse(G_test, Gr))
    plt.figure(figsize=(5,4)); plt.plot(Ks, geo_errs, marker='o')
    plt.xlabel('Number of eigen-warpings K'); plt.ylabel('Mean landmark squared distance')
    plt.title('Landmark reconstruction error vs K'); plt.grid(True, alpha=0.3)
    plt.savefig(outdir/'error_curve_landmarks.png', dpi=200, bbox_inches='tight'); plt.close()

    # Combined pipeline (10 geom + K app)
    mean_pts = mean_shape_pts
    aligned_train_V = []
    for imgp, lmkp in zip(train_imgs, train_lmks):
        rgb = load_rgb(imgp); pts = load_landmark_file(lmkp)
        wrgb = warp_image_to_mean(rgb, pts, mean_pts)
        aligned_train_V.append(to_value_channel(wrgb).reshape(-1))
    aligned_train_V = np.stack(aligned_train_V, axis=0)
    pca_app_aligned, _ = fit_pca(aligned_train_V, n_components=50)

    comb_errs, pairs_20 = [], []
    for K in Ks:
        errs = []
        if K == 50: pairs_20 = []
        for imgp, lmkp in zip(test_imgs, test_lmks):
            rgb = load_rgb(imgp); pts = load_landmark_file(lmkp)
            Gr10, _ = project_reconstruct(pca_geo, pts.reshape(1,-1), k=10)
            Gr10 = Gr10.reshape(68,2)
            rgb_mean = warp_image_to_mean(rgb, pts, mean_pts)
            V_mean = to_value_channel(rgb_mean).reshape(1,-1)
            VrK, _ = project_reconstruct(pca_app_aligned, V_mean, k=K)
            VrK = VrK.reshape(H,W)
            rgb_rec_at_mean = from_value_channel(VrK, rgb_mean)
            rgb_final = piecewise_affine_warp(rgb_rec_at_mean, mean_pts, Gr10)
            V_orig, V_rec = to_value_channel(rgb), to_value_channel(rgb_final)
            errs.append(np.mean((V_orig - V_rec)**2))
            if K == 50 and len(pairs_20) < 20:
                pairs_20.append((np.clip(V_orig.reshape(-1),0,1),
                                 np.clip(V_rec.reshape(-1),0,1)))
        comb_errs.append(float(np.mean(errs)))
        if K == 50:
            side_by_side_grid(pairs_20, outdir/'recon_combined_20pairs_K50.png', H, W,
                              title='Combined (10-geom + 50-app) 20 test examples')

    plt.figure(figsize=(5,4)); plt.plot(Ks, comb_errs, marker='o')
    plt.xlabel('Number of appearance eigenfaces K (geom fixed at 10)')
    plt.ylabel('Avg per-pixel MSE (test)')
    plt.title('Combined reconstruction error vs K'); plt.grid(True, alpha=0.3)
    plt.savefig(outdir/'error_curve_combined.png', dpi=200, bbox_inches='tight'); plt.close()

    # Synthesis (50 faces)
    n_synth = 50
    lam_geo = pca_geo.explained_variance_[:10]
    lam_app = pca_app_aligned.explained_variance_[:50]
    z_geo = sample_latent(lam_geo, n_synth)
    z_app = sample_latent(lam_app, n_synth)
    synth_imgs = []
    for i in range(n_synth):
        Gs = pca_geo.mean_ + (z_geo[i] @ pca_geo.components_[:10]).reshape(-1)
        Gs = Gs.reshape(68,2)
        Vs = pca_app_aligned.mean_ + (z_app[i] @ pca_app_aligned.components_[:50])
        Vs = Vs.reshape(H,W)
        hsv = np.zeros((H,W,3), dtype=np.float32); hsv[...,2] = np.clip(Vs, 0, 1)
        rgb_at_mean = color.hsv2rgb(hsv)
        rgb_synth = piecewise_affine_warp(rgb_at_mean, mean_pts, Gs)
        synth_imgs.append(np.clip(rgb_synth,0,1))
    save_grid(synth_imgs, outdir/'synthesized_50.png', nrow=7, ncol=7, title='Random Synthesized Faces')

    # Fisher LDA (gender)
    m_imgs = list_sorted_images(args.male_images)
    f_imgs = list_sorted_images(args.female_images)
    m_lmks = list_sorted_landmarks(args.male_landmarks)
    f_lmks = list_sorted_landmarks(args.female_landmarks)
    assert len(m_imgs) == len(m_lmks) and len(f_imgs) == len(f_lmks)
    assert len(m_imgs) + len(f_imgs) == 1000

    all_imgs = m_imgs + f_imgs
    all_lmks = m_lmks + f_lmks
    y = np.array([0]*len(m_imgs) + [1]*len(f_imgs), dtype=np.int64)

    tr_i, tr_l, te_i, te_l = split_train_test(all_imgs, all_lmks, 800)
    y_train = y[:800]; y_test = y[800:]

    def build_feats(img_list, lmk_list):
        G, A = [], []
        for ip, lp in zip(img_list, lmk_list):
            rgb = load_rgb(ip); pts = load_landmark_file(lp)
            g10 = (pca_geo.transform(pts.reshape(1,-1)))[0][:10]; G.append(g10)
            rgb_mean = warp_image_to_mean(rgb, pts, mean_pts)
            V = to_value_channel(rgb_mean).reshape(1,-1)
            a50 = (pca_app_aligned.transform(V))[0][:50]; A.append(a50)
        return np.hstack([np.array(G), np.array(A)])  # [N, 60]

    X_train_60 = build_feats(tr_i, tr_l)
    X_test_60  = build_feats(te_i, te_l)

    clf = LDA(n_components=1)
    clf.fit(X_train_60, y_train)
    y_pred = clf.predict(X_test_60)
    acc_60 = accuracy_score(y_test, y_pred)

    # Simple 2D PCA scatters
    pca2 = PCA(n_components=2)
    G2 = pca2.fit_transform(np.vstack([X_train_60[:,:10], X_test_60[:,:10]]))
    A2 = pca2.fit_transform(np.vstack([X_train_60[:,10:], X_test_60[:,10:]]))
    X2 = pca2.fit_transform(np.vstack([X_train_60, X_test_60]))

    def save_scatter(Z2, y_all, split_idx, path, title):
        plt.figure(figsize=(4.8,4.2))
        z_tr = Z2[:split_idx]; y_tr = y_all[:split_idx]
        z_te = Z2[split_idx:]; y_te = y_all[split_idx:]
        plt.scatter(z_tr[y_tr==0,0], z_tr[y_tr==0,1], s=10, alpha=0.5, label='male (train)')
        plt.scatter(z_tr[y_tr==1,0], z_tr[y_tr==1,1], s=10, alpha=0.5, label='female (train)')
        plt.scatter(z_te[y_te==0,0], z_te[y_te==0,1], s=16, marker='x', label='male (test)')
        plt.scatter(z_te[y_te==1,0], z_te[y_te==1,1], s=16, marker='x', label='female (test)')
        plt.legend(fontsize=8, loc='best'); plt.title(title)
        plt.tight_layout(); plt.savefig(path, dpi=200); plt.close()

    y_all = y; split_idx = 800
    save_scatter(G2, y_all, split_idx, outdir/'scatter_geom_pca2.png', 'Geometry (10D) projected to 2D PCA')
    save_scatter(A2, y_all, split_idx, outdir/'scatter_app_pca2.png',  'Appearance (50D) projected to 2D PCA')
    save_scatter(X2, y_all, split_idx, outdir/'scatter_combined_pca2.png','Combined (60D) projected to 2D PCA')

    with open(outdir/'fld_results.txt','w') as f:
        f.write(f'FLD test accuracy (combined 60D features): {acc_60:.4f}\n')

    print(f'[OK] Saved all figures to: {outdir.resolve()}')
    print(f'[OK] FLD test accuracy (combined 60D): {acc_60:.4f}')

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--images', default='./images', type=str)
    parser.add_argument('--landmarks', default='./landmarks', type=str)
    parser.add_argument('--male_images', default='./male_images', type=str)
    parser.add_argument('--female_images', default='./female_images', type=str)
    parser.add_argument('--male_landmarks', default='./male_landmarks', type=str)
    parser.add_argument('--female_landmarks', default='./female_landmarks', type=str)
    parser.add_argument('--size', default=128, type=int)
    parser.add_argument('--outdir', default='./outputs', type=str)
    args = parser.parse_args()
    main(args)