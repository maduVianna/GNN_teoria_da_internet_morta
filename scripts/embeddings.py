from sentence_transformers import SentenceTransformer
import json
import numpy as np

#Baixando modelo pré treinado para gerar embeddings de sentenças
model = SentenceTransformer('all-MiniLM-L6-v2')


def get_embeddings(texts):
       return model.encode(texts)


def main():
    texts = []
    with open('../data/inputs/validation.json', 'r') as f:
        data = json.load(f)

    for item in data:
        texts.append(item.get('text', ''))

    embeddings = get_embeddings(texts)
    print(embeddings)

    #Salvando embeddings em um arquivo .npy (para não precisar recalcular toda vez que rodar o código)
    np.save('../data/embeddings/validation_embeddings.npy', embeddings)


if __name__ == "__main__":
    main()