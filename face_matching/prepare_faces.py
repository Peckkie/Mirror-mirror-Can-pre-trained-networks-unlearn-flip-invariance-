"""
CelebA -> cropped faces, training triplets and test pairs.

--celeba_dir holds img_celeba/ (the in-the-wild images), Anno/identity_CelebA.txt and Anno/list_bbox_celeba.txt.
Every image of the identities in celeba_identities.csv is cropped to its CelebA bounding box.

Writes to --out_dir:
  <subset>/<identity>/<image>.jpg
  triplets.csv   anchor, positive, negative, subset (train and val)
  pairs.csv      image1, image2, identity1, identity2, same (test1, test2 and test3; no pair mixes two test sets)
"""
import argparse
import csv
import random
from collections import defaultdict
from itertools import combinations, permutations, product
from pathlib import Path

from PIL import Image

LEFT_OUT = {'174980.jpg'}  # identity 330: not in the training images of the paper
IMAGES_PER_IDENTITY = {'train': 10, 'val': 3}  # anchors and positives come from this many images of each identity


def write_csv(path, header, rows):
    with open(path, 'w', newline='') as f:
        csv.writer(f, lineterminator='\n').writerows([header] + rows)


def read_annotations(anno_dir, subset_of):
    images, boxes = defaultdict(list), {}
    for line in open(anno_dir / 'identity_CelebA.txt'):
        name, identity = line.split()
        if identity in subset_of and name not in LEFT_OUT:
            images[identity].append(name)
    for line in open(anno_dir / 'list_bbox_celeba.txt'):
        fields = line.split()
        if len(fields) == 5 and fields[0].endswith('.jpg'):  # skip the two header lines
            boxes[fields[0]] = [int(v) for v in fields[1:]]
    return {i: sorted(names) for i, names in images.items()}, boxes


def make_triplets(faces, n_images):
    """Every ordered pair of the first n images of an identity, each with one random image of another identity."""
    triplets = []
    for identity, paths in faces.items():
        others = [i for i in faces if i != identity]
        for anchor, positive in permutations(paths[:n_images], 2):
            triplets.append([anchor, positive, random.choice(faces[random.choice(others)])])
    random.shuffle(triplets)
    return triplets


def make_pairs(faces):
    """Every pair of two images inside one test set."""
    same = [[a, b, i, i, 1] for i, paths in faces.items() for a, b in combinations(paths, 2)]
    different = [[a, b, i, j, 0] for i, j in combinations(faces, 2) for a, b in product(faces[i], faces[j])]
    return same + different


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--celeba_dir', type=Path, required=True)
    ap.add_argument('--out_dir', type=Path, required=True)
    ap.add_argument('--identities', type=Path, default=Path(__file__).parent / 'celeba_identities.csv')
    ap.add_argument('--seed', type=int, default=0, help='for the random negatives and the order of the triplets')
    args = ap.parse_args()
    random.seed(args.seed)

    with open(args.identities) as f:
        subset_of = {row['identity']: row['subset'] for row in csv.DictReader(f)}
    images, boxes = read_annotations(args.celeba_dir / 'Anno', subset_of)

    faces = defaultdict(dict)  # subset -> identity -> paths inside out_dir
    for identity, subset in subset_of.items():
        (args.out_dir / subset / identity).mkdir(parents=True, exist_ok=True)
        faces[subset][identity] = [f'{subset}/{identity}/{name}' for name in images[identity]]
        for name, path in zip(images[identity], faces[subset][identity]):
            x, y, width, height = boxes[name]
            image = Image.open(args.celeba_dir / 'img_celeba' / name).convert('RGB')
            image.crop((x, y, x + width, y + height)).save(args.out_dir / path, quality=75)

    triplets = [t + [s] for s, n in IMAGES_PER_IDENTITY.items() for t in make_triplets(faces[s], n)]
    pairs = [p for s in ('test1', 'test2', 'test3') for p in make_pairs(faces[s])]
    write_csv(args.out_dir / 'triplets.csv', ['anchor', 'positive', 'negative', 'subset'], triplets)
    write_csv(args.out_dir / 'pairs.csv', ['image1', 'image2', 'identity1', 'identity2', 'same'], pairs)

    for subset, by_identity in faces.items():
        print(f'{subset}: {len(by_identity)} identities, {sum(map(len, by_identity.values()))} images')
    for subset in IMAGES_PER_IDENTITY:
        print(f'{subset}: {sum(t[3] == subset for t in triplets)} triplets')
    same = sum(p[4] for p in pairs)
    print(f'test: {same} same-person pairs, {len(pairs) - same} different-person pairs')


if __name__ == '__main__':
    main()
