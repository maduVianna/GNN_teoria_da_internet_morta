from datasets import load_dataset

dataset = load_dataset(
    "redasers/Unmasking-the-Imposters",
    "qwen2-7b-instruct"
)

train = dataset["train"]
validation = dataset["validation"]
test = dataset["test"]

df_train = train.to_pandas()
df_validation = validation.to_pandas()
df_test = test.to_pandas()

df_train.to_json(
    "train.json",
    orient="records",
    force_ascii=False,
    indent=4
)

df_validation.to_json(
    "validation.json",
    orient="records",
    force_ascii=False,
    indent=4
)

df_test.to_json(
    "test.json",
    orient="records",
    force_ascii=False,
    indent=4
)