import os
import shlex
import argparse
from tqdm import tqdm

# for python3: read in python2 pickled files
import _pickle as cPickle

import gzip
from sklearn.cluster import MiniBatchKMeans
from sklearn.svm import LinearSVC
from sklearn.linear_model import Ridge
from sklearn.preprocessing import normalize
import numpy as np
import cv2
from parmap import parmap

def parseArgs(parser):
    parser.add_argument('--labels_test', 
                        help='contains test images/descriptors to load + labels')
    parser.add_argument('--labels_train', 
                        help='contains training images/descriptors to load + labels')
    parser.add_argument('-s', '--suffix',
                        default='_SIFT_patch_pr.pkl.gz',
                        help='only chose those images with a specific suffix')
    parser.add_argument('--in_test',
                        help='the input folder of the test images / features')
    parser.add_argument('--in_train',
                        help='the input folder of the training images / features')
    parser.add_argument('--overwrite', action='store_true',
                        help='do not load pre-computed encodings')
    parser.add_argument('--powernorm', action='store_true',
                        help='use powernorm')
    parser.add_argument('--gmp', action='store_true',
                        help='use generalized max pooling')
    parser.add_argument('--gamma', default=1, type=float,
                        help='regularization parameter of GMP')
    parser.add_argument('--C', default=1000, type=float, 
                        help='C parameter of the SVM')
    return parser


def getFiles(folder, pattern, labelfile):
    """ 
    returns files and associated labels by reading the labelfile 
    parameters:
        folder: inputfolder
        pattern: new suffix
        labelfiles: contains a list of filename and labels
    return: absolute filenames + labels 
    """
    # read labelfile
    with open(labelfile, 'r') as f:
        all_lines = f.readlines()
    
    # get filenames from labelfile
    all_files = []
    labels = []
    check = True
    for line in all_lines:
        # using shlex we also allow spaces in filenames when escaped w. ""
        splits = shlex.split(line)
        file_name = splits[0]
        class_id = splits[1]

        # strip all known endings, note: os.path.splitext() doesnt work for
        # '.' in the filenames, so let's do it this way...
        for p in ['.pkl.gz', '.txt', '.png', '.jpg', '.tif', '.ocvmb','.csv']:
            if file_name.endswith(p):
                file_name = file_name.replace(p,'')

        # get now new file name
        true_file_name = os.path.join(folder, file_name + pattern)
        all_files.append(true_file_name)
        labels.append(class_id)

    return all_files, labels


def loadRandomDescriptors(files, max_descriptors):
    """ 
    load roughly `max_descriptors` random descriptors
    parameters:
        files: list of filenames containing local features of dimension D
        max_descriptors: maximum number of descriptors (Q)
    returns: QxD matrix of descriptors
    """
    # let's just take 100 files to speed-up the process
    max_files = 100
    indices = np.random.permutation(max_files)
    files = np.array(files)[indices]
   
    # rough number of descriptors per file that we have to load
    max_descs_per_file = int(max_descriptors / len(files))

    descriptors = []
    for i in tqdm(range(len(files))):
        with gzip.open(files[i], 'rb') as ff:
            # for python2
            # desc = cPickle.load(ff)
            # for python3
            desc = cPickle.load(ff, encoding='latin1')
            
        # get some random ones
        indices = np.random.choice(len(desc),
                                   min(len(desc),
                                       int(max_descs_per_file)),
                                   replace=False)
        desc = desc[ indices ]
        descriptors.append(desc)
    
    descriptors = np.concatenate(descriptors, axis=0)
    return descriptors


def dictionary(descriptors, n_clusters):
    """ 
    return cluster centers for the descriptors 
    parameters:
        descriptors: NxD matrix of local descriptors
        n_clusters: number of clusters = K
    returns: KxD matrix of K clusters
    """
    mbk = MiniBatchKMeans(n_clusters=n_clusters, batch_size=4096, random_state=42)
    mbk.fit(descriptors)
    return mbk.cluster_centers_


def assignments(descriptors, clusters):
    """ 
    compute assignment matrix
    parameters:
        descriptors: TxD descriptor matrix
        clusters: KxD cluster matrix
    returns: TxK assignment matrix
    """
    desc_sq = np.sum(descriptors**2, axis=1, keepdims=True) # T x 1
    clu_sq = np.sum(clusters**2, axis=1) # K
    cross = descriptors.dot(clusters.T) # T x K
    dists = desc_sq + clu_sq[np.newaxis, :] - 2 * cross

    nn = np.argmin(dists, axis=1)

    # create hard assignment
    assignment = np.zeros( (len(descriptors), len(clusters)), dtype=np.float32 )
    assignment[np.arange(len(descriptors)), nn] = 1.0


    return assignment


def vlad(files, mus, powernorm, gmp=False, gamma=1000):
    """
    compute VLAD encoding for each files
    parameters: 
        files: list of N files containing each T local descriptors of dimension
        D
        mus: KxD matrix of cluster centers
        gmp: if set to True use generalized max pooling instead of sum pooling
    returns: NxK*D matrix of encodings
    """
    K = mus.shape[0]
    encodings = []


    for f in tqdm(files):
        with gzip.open(f, 'rb') as ff:
            desc = cPickle.load(ff, encoding='latin1')
        desc = np.asarray(desc)
        if desc is None or len(desc)==0:
            # empty descriptor file -> zero encoding
            encodings.append(np.zeros((K * mus.shape[1],), dtype=np.float32))
            continue
        a = assignments(desc, mus)
        T,D = desc.shape
        f_enc = np.zeros( (D*K), dtype=np.float32)
        for k in range(mus.shape[0]):
            # select descriptors assigned to cluster k
            idx = np.where(a[:,k] > 0)[0]
            if len(idx) == 0:
                continue
            R = desc[idx] - mus[k][np.newaxis, :]
            if not gmp:
                # sum pooling of residuals
                S = np.sum(R, axis=0)
            else:
                # Generalized Max Pooling (GMP) per-cluster implementation
                # Following formulation: aggregated = Phi * (Phi^T Phi + gamma I)^{-1} 1
                # where Phi is D x T_k (we use R^T)
                Phi = R.T # D x T_k
                # compute small T_k x T_k matrix
                Gram = Phi.T.dot(Phi) # T_k x T_k
                # regularize
                A = Gram + gamma * np.eye(Gram.shape[0])
                try:
                    ones = np.ones((Gram.shape[0],), dtype=np.float32)
                    alpha = np.linalg.solve(A, ones)
                    S = (Phi.dot(alpha)).ravel() # D
                except np.linalg.LinAlgError:
                    # fallback to sum pooling
                    S = np.sum(R, axis=0)
            f_enc[k*D:(k+1)*D] = S
        # c) power normalization
        if powernorm:
            # signed square-root (powernorm with 0.5)
            f_enc = np.sign(f_enc) * np.sqrt(np.abs(f_enc) + 1e-12)

        # l2 normalization
        f_enc = f_enc.astype(np.float32)
        norm = np.linalg.norm(f_enc)
        if norm > 0:
            f_enc = f_enc / norm

        encodings.append(f_enc)

    encodings = np.stack(encodings, axis=0)
    return encodings


def esvm(encs_test, encs_train, C=1000):
    """ 
    compute a new embedding using Exemplar Classification
    compute for each encs_test encoding an E-SVM using the
    encs_train as negatives   
    parameters: 
        encs_test: NxD matrix
        encs_train: MxD matrix

    returns: new encs_test matrix (NxD)
    """

    encs_test = np.asarray(encs_test, dtype=np.float32)
    encs_train = np.asarray(encs_train, dtype=np.float32)

    def loop(i):
        x_pos = encs_test[i:i+1]
        X = np.vstack([x_pos, encs_train])
        y = np.hstack([1, -1 * np.ones(encs_train.shape[0])])
        # train a linear SVM (exemplar SVM). Use high max_iter to ensure convergence
        clf = LinearSVC(C=C, class_weight='balanced', max_iter=10000)
        try:
            clf.fit(X, y)
            # get weight vector and normalize
            w = clf.coef_.ravel()
        except Exception:
            # if SVM fails, fallback to using the original descriptor
            w = x_pos.ravel()
        # l2 normalize
        norm = np.linalg.norm(w)
        if norm > 0:
            w = w / norm
        return w[np.newaxis, :]

    new_encs = list(map( loop, tqdm(range(len(encs_test)))))
    new_encs = np.concatenate(new_encs, axis=0)
    # return new encodings
    return new_encs


def distances(encs):
    """ 
    compute pairwise distances 

    parameters:
        encs:  TxK*D encoding matrix
    returns: TxT distance matrix
    """
    encs_norm = encs.astype(np.float32)
    # l2 normalize rows
    norms = np.linalg.norm(encs_norm, axis=1, keepdims=True)
    norms[ norms==0 ] = 1.0
    encs_norm = encs_norm / norms

    sim = encs_norm.dot(encs_norm.T)
    dists = 1.0 - sim
    # mask out distance with itself
    np.fill_diagonal(dists, np.finfo(dists.dtype).max)
    return dists


def evaluate(encs, labels):
    """
    evaluate encodings assuming using associated labels
    parameters:
        encs: TxK*D encoding matrix
        labels: array/list of T labels
    """
    dist_matrix = distances(encs)
    # sort each row of the distance matrix
    indices = dist_matrix.argsort()

    n_encs = len(encs)

    mAP = []
    correct = 0
    for r in range(n_encs):
        precisions = []
        rel = 0
        for k in range(n_encs-1):
            if labels[ indices[r,k] ] == labels[ r ]:
                rel += 1
                precisions.append( rel / float(k+1) )
                if k == 0:
                    correct += 1
        avg_precision = np.mean(precisions)
        mAP.append(avg_precision)
    mAP = np.mean(mAP)

    print('Top-1 accuracy: {} - mAP: {}'.format(float(correct) / n_encs, mAP))


if __name__ == '__main__':
    parser = argparse.ArgumentParser('retrieval')
    parser = parseArgs(parser)
    args = parser.parse_args()
    np.random.seed(42) # fix random seed
   
    # a) dictionary
    files_train, labels_train = getFiles(args.in_train, args.suffix,
                                         args.labels_train)
    print('#train: {}'.format(len(files_train)))
    if not os.path.exists('mus.pkl.gz'):
        # sample descriptors and compute dictionary
        descriptors = loadRandomDescriptors(files_train, max_descriptors=100000)
        print('> loaded {} descriptors:'.format(len(descriptors)))

        # cluster centers
        print('> compute dictionary')
        mus = dictionary(descriptors, n_clusters=64)
        with gzip.open('mus.pkl.gz', 'wb') as fOut:
            cPickle.dump(mus, fOut, -1)
    else:
        with gzip.open('mus.pkl.gz', 'rb') as f:
            mus = cPickle.load(f)

  
    # b) VLAD encoding
    print('> compute VLAD for test')
    files_test, labels_test = getFiles(args.in_test, args.suffix,
                                       args.labels_test)
    print('#test: {}'.format(len(files_test)))
    fname = 'enc_test_gmp{}.pkl.gz'.format(gamma) if args.gmp else 'enc_test.pkl.gz'
    if not os.path.exists(fname) or args.overwrite:
        enc_test = vlad(files_test, mus, args.powernorm, gmp=args.gmp, gamma=args.gamma)
        with gzip.open(fname, 'wb') as fOut:
            cPickle.dump(enc_test, fOut, -1)
    else:
        with gzip.open(fname, 'rb') as f:
            enc_test = cPickle.load(f)
   
    # cross-evaluate test encodings
    print('> evaluate')
    evaluate(enc_test, labels_test)

    # d) compute exemplar svms
    print('> compute VLAD for train (for E-SVM)')
    fname = 'enc_train_gmp{}.pkl.gz'.format(gamma) if args.gmp else 'enc_train.pkl.gz'
    if not os.path.exists(fname) or args.overwrite:
        enc_train = vlad(files_train, mus, args.powernorm, gmp=args.gmp, gamma=args.gamma)
        with gzip.open(fname, 'wb') as fOut:
            cPickle.dump(enc_train, fOut, -1)
    else:
        with gzip.open(fname, 'rb') as f:
            enc_train = cPickle.load(f)

    print('> esvm computation')
    enc_test_esvm = esvm(enc_test, enc_train, C=args.C)

    # eval
    evaluate(enc_test, labels_test)
    print('> evaluate')

    print('> evaluate (E-SVM transformed test)')
    evaluate(enc_test_esvm, labels_test)
    print('> done')