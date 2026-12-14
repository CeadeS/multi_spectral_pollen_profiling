import numpy as np



def get_min_split_groups_function(groups, sample_count):
    print(f"USE GET MIN SPLIT GROUPS FUNCTION CUSTOM SPLIT FUNCTION sample_count = {sample_count}")

    def min_split(self, split='train', n_crossval_split=-1, n_crossval=None, eval_proportion=.2):
        a = self.metadata.groupby(groups, group_keys=False).apply(
            lambda x: x.sample(min(len(x), max(int(len(x) * (1 - eval_proportion)), sample_count))))
        if split == "val":
            a = self.metadata[~self.metadata.idx.isin(a.idx)]
        #self.indices = list(np.array(self.indices)[a.index])
        self.indices = np.array(self.indices)[np.isin(self.indices, a.index)].tolist()

    return min_split

def get_filter_metadata_pop_group_function(groups, *args):
    print(f"Using the column {groups[0]} to filter keys {groups[1:]}")

    def min_split(self, split='train', n_crossval_split=-1, n_crossval=None, eval_proportion=.2):
        b = self.metadata[self.metadata[groups[0]].isin(groups[1:])]
        a = b.sample(int(len(b) * (1 - eval_proportion)))
        print(f"Filtered {len(b)}, from {len(self.metadata)} Elements")
        if split == "val":
            a = b[~b.idx.isin(a.idx)]
        self.indices = np.array(self.indices)[np.isin(self.indices, a.index)].tolist()

    return min_split

def get_leave_one_out_split_groups_function(groups, *args):
    print("USE LEAVE ONE OUT SPLIT GROUPS FUNCTION CUSTOM SPLIT FUNCTION")

    def min_split(self, split='train', n_crossval_split=-1, n_crossval=None, eval_proportion=.2):
        a = self.metadata[self.metadata[groups[-1]] == str(n_crossval_split)]
        if split == "train":
            a = self.metadata[~self.metadata.idx.isin(a.idx)]
        #self.indices = list(np.array(self.indices)[a.index])
        self.indices = np.array(self.indices)[np.isin(self.indices, a.index)].tolist()

    return min_split

import numpy as np
import pandas as pd

import numpy as np
import pandas as pd

def get_grouped_split_function(groups, sample_count, seed):
    """
    Returns a function that splits data ensuring CIF groups stay together.
    Uses efficient pandas operations for the split.

    Args:
        groups: List where first element is column(s) to group by (e.g. ['cif'])
               and second element contains valid pop values
        sample_count: Minimum samples per group (not used in current implementation)
        seed: Random seed for reproducibility
    """
    print(f"Using grouped split function with sample_count={sample_count}")
    
    def split_function(self, split='train', n_crossval_split=-1, n_crossval=None, eval_proportion=.5):
        # Set seed if provided
        if seed is not None:
            np.random.seed(seed)
            #print("Random seed test:", np.random.randint(0, 10, (5)))
        self.metadata.index = list(range(len(self.metadata)))
        
        # Create working copy with original indices
        meta = self.metadata.copy()
        meta['ridx'] = self.indices
        
        # Filter by pop values
        meta = meta[meta['pop'].isin(groups[1])]
        
        # Get train split using pandas operations
        train = meta[meta.cif.isin(
            meta.groupby(groups[0]).head(1)  # Get one row per combinations of 'l_id' and 'cif'
                .groupby(groups[0][0])      # Group cifs per l_id
                .apply(lambda x: x.sample(frac=1-eval_proportion, random_state=seed))  # Random sample
                .cif
        )]
        
        # Get validation split as complement#
        val = meta[~meta.cif.isin(train.cif)]
        
        # Verify no CIF overlap
        assert len(set(train.cif) & set(val.cif)) == 0, "CIF overlap detected!"
        assert len(set(train.l_id).intersection(set(val.l_id))) == len(set(val.l_id)), "val labels mmust be in train!"
        print("train labels", len(set(train.l_id)),"val labels", len(set(val.l_id)))
        
        print(len(train), len(val))
        
        # Update indices based on split
        self.indices = np.array(self.indices)[np.isin(self.indices, train.index)].tolist() if split == 'train' else np.array(self.indices)[np.isin(self.indices, val.index)].tolist()
        #self.indices = train.ridx.tolist() if split == 'train' else val.ridx.tolist()
    
    return split_function


def get_datasplitter_by_name(name):
    print(f"Using splitting method {name}")
    return eval(name)
