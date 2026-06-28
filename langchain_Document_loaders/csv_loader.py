from langchain_community.document_loaders import CSVLoader

loader = CSVLoader(file_path='customers-100.csv')

data = loader.load()

print(len(data))
print(data[0])