import kagglehub

path = kagglehub.dataset_download(
    "prasad22/daily-transactions-dataset"
)

print("Path to dataset files:", path)