# Segmentação de músicas do Spotify (aprendizado não supervisionado)

Projeto de Aprendizado de Máquina Não Supervisionado.
Autores: Daniel Reis e Caio Nunes.

## A pergunta

Se ignorarmos o gênero e olharmos só para o som da música, os algoritmos conseguem descobrir sozinhos grupos de músicas parecidas?

**Resposta:** sim. Encontramos **7 grupos** em **89.578 músicas** usando só 9 características de áudio.

## Dataset

Spotify Tracks Dataset (Kaggle): cerca de 114 mil faixas de 125 gêneros.
O arquivo `dataset.csv` **não está neste repositório**. Baixe-o no Kaggle (procure por "Spotify Tracks Dataset") e coloque na mesma pasta do notebook.

As 9 características de áudio usadas no treino:

| Característica | O que significa |
|---|---|
| danceability | Quão dançante é (0 a 1) |
| energy | Intensidade (0 a 1) |
| loudness | Volume médio, em dB |
| speechiness | Quanto tem de fala (0 a 1) |
| acousticness | Quão acústica é (0 a 1) |
| instrumentalness | Chance de não ter vocal (0 a 1) |
| liveness | Chance de ser gravada ao vivo (0 a 1) |
| valence | Positividade, 1 é alegre (0 a 1) |
| tempo | Velocidade, em BPM |

O gênero **não entra no treino**. Ele só serve para conferir os grupos no final.

## O que foi feito

1. **Carga:** leitura do CSV com pandas.
2. **Limpeza:** remoção da coluna de índice, nulos, 24.259 músicas repetidas (pelo `track_id`) e 162 linhas inválidas (tempo ou compasso igual a 0). Sobraram 89.578 músicas.
3. **Gráficos:** histogramas, correlação e perfil dos gêneros.
4. **Divisão:** 70% treino (62.704), 15% validação (13.437) e 15% teste (13.437). Os dados foram padronizados só com o treino.
5. **Algoritmos:** K-Means, Gaussian Mixture, Hierárquico e DBSCAN, comparados na mesma amostra de 10 mil músicas.
6. **Métricas:** Silhouette (maior é melhor) e Davies-Bouldin (menor é melhor).
7. **Produção:** modelo salvo em `modelo_spotify.joblib` e função `descobrir_cluster()`.

## Resultados

| Algoritmo | Silhouette | Davies-Bouldin | Observação |
|---|---|---|---|
| K-Means | 0,200 | 1,38 | Escolhido: interpretável e classifica música nova |
| DBSCAN | 0,251 | 1,12 | 18,4% das músicas viram ruído |
| Hierárquico | 0,150 | 1,61 | Lento, só roda em amostra |
| Gaussian Mixture | -0,007 | 3,45 | Grupos muito sobrepostos |

O K-Means (k = 7) teve Silhouette de 0,201 no treino, 0,193 na validação e 0,197 no teste.

## Os 7 grupos

| Cluster | Nome | Músicas |
|---|---|---|
| 0 | Faladas | 1.042 |
| 1 | Rápidas e potentes | 20.101 |
| 2 | Calmas e acústicas | 18.117 |
| 3 | Dançantes e alegres | 27.516 |
| 4 | Instrumentais | 10.077 |
| 5 | Ambiente/clássica | 6.489 |
| 6 | Ao vivo | 6.236 |

Os nomes são uma interpretação nossa, feita a partir do mapa de calor do perfil de cada grupo.

## Gráficos

### Distribuição das características
![Histogramas das características](gráficos/1_histogramas_caracteristicas.png)

A maioria das músicas tem pouca fala, tem vocal e não é ao vivo.

### Correlação entre as características
![Correlação](gráficos/2_correlacao.png)

Energy e loudness andam juntas (0,76). Energy e acousticness andam em sentido oposto (-0,74).

### Perfil de alguns gêneros
![Perfil dos gêneros](gráficos/3_perfil_dos_generos.png)

O som muda de um gênero para outro: a clássica é calma, acústica e instrumental, e o metal é energético e alto.

### Escolha do k (cotovelo e Silhouette)
![Cotovelo e Silhouette](gráficos/4_cotovelo_e_silhouette.png)

Fora o k = 2, o pico do Silhouette é em k = 7.

### Comparação dos algoritmos
![Comparação dos algoritmos](gráficos/5_comparacao_algoritmos.png)

O DBSCAN tem os melhores números, mas descarta 18,4% das músicas como ruído. Escolhemos o K-Means.

### Perfil de cada cluster
![Perfil dos clusters](gráficos/6_perfil_dos_clusters.png)

Valores em desvios-padrão em relação à média geral: vermelho é acima da média e azul é abaixo.

### Clusters no PCA
![PCA dos clusters](gráficos/7_pca_dos_clusters.png)

O PCA reduz as 9 características a 2 eixos só para desenhar. Os grupos aparecem encostados, o que combina com o Silhouette baixo.

## Como rodar

```bash
pip install -r requirements.txt
jupyter notebook projeto_spotify.ipynb
```

Coloque o `dataset.csv` na mesma pasta do notebook antes de executar.

## Como usar o modelo salvo

```python
import joblib
import pandas as pd

modelo = joblib.load("modelo_spotify.joblib")

def descobrir_cluster(musica):
    linha = pd.DataFrame([musica])[modelo["features"]]
    return int(modelo["kmeans"].predict(modelo["scaler"].transform(linha))[0])

musica = {"danceability": 0.85, "energy": 0.80, "loudness": -5.0,
          "speechiness": 0.06, "acousticness": 0.10,
          "instrumentalness": 0.0, "liveness": 0.12,
          "valence": 0.80, "tempo": 124.0}

print(descobrir_cluster(musica))  # 3 (dançantes e alegres)
```

Use a mesma versão do scikit-learn do notebook ao carregar o arquivo `.joblib`.

## Limitações

- As características de áudio não captam letra, idioma nem cultura.
- O Silhouette é baixo (cerca de 0,2): as músicas formam uma nuvem contínua, sem fronteiras nítidas.
- Grupo não é o mesmo que gênero.

## Tecnologias

Python, pandas, numpy, matplotlib, seaborn, scikit-learn e joblib.
