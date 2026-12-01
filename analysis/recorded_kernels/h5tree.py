"""Print the tree of an HDF5 file: groups, dataset shapes and dtypes, attributes.

Usage: python -I h5tree.py FILE [MAX_DEPTH] [MAX_CHILDREN]
"""
import sys

import h5py


def walk(group, depth, max_depth, max_children, indent=""):
    keys = list(group.keys())
    for i, key in enumerate(keys):
        if i >= max_children:
            print(f"{indent}... {len(keys) - max_children} more")
            break
        try:
            item = group[key]
        except Exception as exc:
            print(f"{indent}{key}: unreadable ({exc})")
            continue
        attrs = {k: (v if getattr(v, "size", 1) < 6 else "...")
                 for k, v in item.attrs.items()}
        if isinstance(item, h5py.Dataset):
            print(f"{indent}{key}: {item.shape} {item.dtype} {attrs or ''}")
        else:
            print(f"{indent}{key}/ {attrs or ''}")
            if depth < max_depth:
                walk(item, depth + 1, max_depth, max_children, indent + "  ")


def main():
    max_depth = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    max_children = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    with h5py.File(sys.argv[1], "r") as fh:
        walk(fh, 0, max_depth, max_children)


if __name__ == "__main__":
    main()
