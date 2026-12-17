"""Make the ultrasound CSV files that the training and the tests read. The images and their lists are not public.

Laboratory data: one row per image with the columns Case, fold (1 to 10), "Path Crop" and Sub_class_New.
    python make_ultrasound_splits.py --lab_csv all_images.csv --out_dir splits
    folds 4-10 -> train.csv, fold 3 -> val.csv, folds 1-2 -> test_lab.csv

Field data: a separate test set with its own column names. Images without one of the 15 labels are left out.
    python make_ultrasound_splits.py --field_csv field_images.csv --out_dir splits
    -> test_field.csv
"""
import argparse
import os

import pandas as pd

SPLITS = {'train': range(4, 11), 'val': [3], 'test_lab': [1, 2]}
CLASSES = ['AB01', 'AB02', 'AB03', 'AB04', 'AB05', 'AB06', 'AB07', 'AB081', 'AB082', 'AB083', 'AB09', 'AB10', 'AB11',
           'AB12', 'Normal']


def write(df, out_dir, name):
    unknown = set(df['Sub_class_New']) - set(CLASSES)
    if unknown:
        raise ValueError(f'{name}: unknown classes {sorted(unknown)}')
    path = os.path.join(out_dir, name + '.csv')
    df.to_csv(path, index=False)
    print(f'{path}: {len(df)} images, {(df["Sub_class_New"] != "Normal").sum()} abnormal')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--lab_csv')
    p.add_argument('--field_csv')
    p.add_argument('--out_dir', required=True)
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    if args.lab_csv:
        df = pd.read_csv(args.lab_csv)
        df = df[~df['Path Crop'].isin(['None', 'Nan'])]
        # normal and abnormal images were collected separately and their case numbers both start at 1
        case = (df['Sub_class_New'] == 'Normal').map({True: 'N', False: 'A'}) + df['Case'].astype(str)
        seen = {}
        for name, folds in SPLITS.items():
            rows = df['fold'].isin(folds)
            write(df[rows], args.out_dir, name)
            for other, cases in seen.items():
                shared = cases & set(case[rows])
                print(f'    cases shared with {other}: {len(shared)}')
            seen[name] = set(case[rows])

    if args.field_csv:
        df = pd.read_csv(args.field_csv)
        df = df[df['Sub_Class_15AB'].isin(CLASSES)].drop(columns=['Path Crop'], errors='ignore')
        df = df.rename(columns={'Path Crop_I7': 'Path Crop', 'Sub_Class_15AB': 'Sub_class_New'})
        write(df[['Case', 'Path Crop', 'Sub_class_New']], args.out_dir, 'test_field')


if __name__ == '__main__':
    main()
