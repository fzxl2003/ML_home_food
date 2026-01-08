import json
import re
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import Dataset
import torch
from scipy.sparse import csr_matrix


class CuisineDataset(Dataset):

    def __init__(self, features, labels=None):
        self.features = features.astype(np.float32)
        if labels is not None:
            self.labels = torch.tensor(labels, dtype=torch.long)
            self.has_labels = True
        else:
            self.labels = None
            self.has_labels = False

    def __len__(self):
        return self.features.shape[0]

    def __getitem__(self, idx):
        if isinstance(self.features, csr_matrix):
            x = torch.from_numpy(self.features[idx].toarray().flatten()).float()
        else:
            x = torch.from_numpy(self.features[idx]).float()

        if self.has_labels:
            y = self.labels[idx]
            return x, y
        else:
            return x


def clean_ingredient_text(ingredients_list):
    quit_word = r"\d+\s*(cup|cups|oz|ounce|ounces|lb|pound|pounds|g|slice|slices|jar|can|bottle|dash|pinch|teaspoon|tablespoon|tsp|tbsp|quart|qt|pkg|package)s?\b"
    lianjie_word = r"[^\w\s-]"

    cleaned_ingredients = []
    for ingredient in ingredients_list:
        text = ingredient.lower()
        text = re.sub(quit_word, "", text)
        text = re.sub(lianjie_word, " ", text)
        text = re.sub(r"\s+", " ", text).strip()

        text = (
            text.replace("freshly ground", "")
            .replace("chopped", "")
            .replace("minced", "")
            .strip()
        )

        if text:
            cleaned_ingredients.append(text)

    return " ".join(cleaned_ingredients)


def create_cuisine_datasets(train_path, test_path):
    with open(train_path, "r") as f:
        train_data = json.load(f)
    with open(test_path, "r") as f:
        test_data = json.load(f)

    train_df = pd.DataFrame(train_data)
    test_df = pd.DataFrame(test_data)

    test_ids = test_df["id"].values

    train_df["cleaned_ingredients"] = train_df["ingredients"].apply(
        clean_ingredient_text
    )
    test_df["cleaned_ingredients"] = test_df["ingredients"].apply(clean_ingredient_text)

    vectorizer = CountVectorizer(binary=True, max_df=0.95, min_df=5)

    vectorizer.fit(train_df["cleaned_ingredients"])

    X_train_sparse = vectorizer.transform(train_df["cleaned_ingredients"])
    X_test_sparse = vectorizer.transform(test_df["cleaned_ingredients"])

    le = LabelEncoder()
    Y_train_encoded = le.fit_transform(train_df["cuisine"])

    train_dataset = CuisineDataset(features=X_train_sparse, labels=Y_train_encoded)
    test_dataset = CuisineDataset(features=X_test_sparse)


    return {
        "train_dataset": train_dataset,
        "test_dataset": test_dataset,
        "label_encoder": le,
        "test_ids": test_ids,
        "input_dim": X_train_sparse.shape[1],
        "num_classes": len(le.classes_),
    }



