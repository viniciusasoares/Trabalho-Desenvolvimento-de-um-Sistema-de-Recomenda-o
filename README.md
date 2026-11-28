# 🎬 Movie Recommender API

Sistema de recomendação de filmes **híbrido** (filtragem colaborativa + baseada em conteúdo + popularidade),
treinado com o dataset [MovieLens](https://grouplens.org/datasets/movielens/) (`ml-latest-small`: ~100 mil
avaliações, ~9,7 mil filmes, 610 usuários), exposto via **FastAPI** e empacotado com **Docker**.

## Sumário
1. [Como executar](#como-executar)
2. [Endpoints](#endpoints)
3. [O modelo de recomendação](#o-modelo-de-recomendação)
4. [Decisões de design](#decisões-de-design)
5. [Testes e avaliação](#testes-e-avaliação)
6. [Estrutura do projeto](#estrutura-do-projeto)
7. [Limitações e melhorias futuras](#limitações-e-melhorias-futuras)

## Como executar

### Com Docker (recomendado)
Pré-requisito: Docker com Compose.

```bash
docker compose up --build
```

Na primeira execução a aplicação baixa o MovieLens e popula o banco SQLite (alguns segundos).
Dataset e banco ficam no volume `recommender-data`, então as execuções seguintes são imediatas.

* Swagger UI (documentação interativa): <http://localhost:8000/docs>
* ReDoc: <http://localhost:8000/redoc>
* Health check: <http://localhost:8000/health>

Para zerar os dados: `docker compose down -v`.

### Sem Docker
Pré-requisito: Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python scripts/download_data.py      # opcional: a API também baixa sozinha
uvicorn app.main:app --reload
```

### Variáveis de ambiente
| Variável | Padrão | Descrição |
|---|---|---|
| `DATA_DIR` | `data` | Pasta do dataset e do banco |
| `DB_PATH` | `<DATA_DIR>/app.db` | Caminho do SQLite |
| `AUTO_DOWNLOAD` | `true` | Baixa o MovieLens se não existir |
| `HYBRID_ALPHA` | `0.7` | Peso do filtro colaborativo (o resto é conteúdo) |
| `POPULARITY_WEIGHT` | `0.1` | Peso do prior de popularidade |

> Se não houver internet, baixe `ml-latest-small.zip` manualmente e extraia em `data/` (deve existir
> `data/ml-latest-small/movies.csv` e `ratings.csv`).

## Endpoints

| Método | Rota | Descrição |
|---|---|---|
| `POST` | `/users` | **Adiciona usuário** (nome e gêneros favoritos opcionais) |
| `GET` | `/users/{id}` | Dados do usuário |
| `PUT` | `/users/{id}/preferences` | **Atualiza preferências** (gêneros favoritos) |
| `POST` | `/items` | **Adiciona filme** ao catálogo |
| `GET` | `/items` | Lista/busca filmes (`search`, `genre`, `limit`, `offset`) |
| `GET` | `/items/{id}` | Dados do filme (nota média e nº de avaliações) |
| `GET` | `/items/{id}/similar` | Filmes parecidos |
| `POST` | `/users/{id}/ratings` | Registra/atualiza uma nota (0.5 a 5.0) |
| `GET` | `/users/{id}/ratings` | Avaliações do usuário |
| `GET` | `/users/{id}/recommendations` | **Recomendações** (`n`, `strategy`) |
| `GET` | `/genres` | Gêneros disponíveis |
| `GET` | `/health` | Status e contagens |

### Exemplo de uso
```bash
# 1. Criar usuário com gêneros favoritos
curl -X POST localhost:8000/users -H 'Content-Type: application/json' \
     -d '{"name": "Ana", "preferred_genres": ["Sci-Fi", "Thriller"]}'
# -> {"id": 611, "name": "Ana", "preferred_genres": ["Sci-Fi", "Thriller"], "n_ratings": 0}

# 2. Recomendações imediatas (cold start: populares nos gêneros favoritos)
curl 'localhost:8000/users/611/recommendations?n=5'

# 3. Avaliar filmes
curl -X POST localhost:8000/users/611/ratings -H 'Content-Type: application/json' \
     -d '{"item_id": 1, "rating": 5}'

# 4. Atualizar preferências
curl -X PUT localhost:8000/users/611/preferences -H 'Content-Type: application/json' \
     -d '{"preferred_genres": ["Comedy"]}'

# 5. Recomendações personalizadas, escolhendo a estratégia
curl 'localhost:8000/users/611/recommendations?n=10&strategy=hybrid'
curl 'localhost:8000/users/1/recommendations?strategy=cf'      # usuário original do MovieLens
```

Cada recomendação traz `score` e `reason` (ex.: *"Parecido com 'Toy Story (1995)', que você avaliou com nota 5"*).

## O modelo de recomendação

Implementado em [`app/recommender.py`](app/recommender.py) com `numpy`, `scipy` e `scikit-learn`.
Três sinais são normalizados (min-max entre os filmes ainda não vistos) e combinados:

```
score = (1 - w_pop) · [ α · CF + (1 - α) · Conteúdo ]  +  w_pop · Popularidade
```
(padrão: α = 0,7 e w_pop = 0,1)

1. **Filtragem colaborativa item-item (cosseno ajustado).** A matriz item × usuário guarda as notas
   *centradas na média de cada usuário*, o que corrige o viés de quem dá sempre notas altas ou baixas.
   Para um usuário, o score de um candidato *j* é `Σ sim(i, j)·(nota_i − média) / (Σ sim(i, j) + λ)`,
   somado sobre os filmes *i* que ele já avaliou. Só similaridades positivas contam; `λ` (shrinkage)
   reduz o score de filmes com pouca evidência.
2. **Baseada em conteúdo.** Cada filme é um vetor TF-IDF de gêneros. O perfil do usuário é a soma desses
   vetores ponderada pelas notas centradas, mais um bônus por gênero favorito declarado
   (`PUT /users/{id}/preferences`). O score é a similaridade de cosseno entre perfil e filme.
3. **Popularidade bayesiana.** `(Σ notas + m·média_global) / (nº notas + m)`: filmes com poucas notas
   são puxados para a média global, evitando que um filme com uma única nota 5 lidere o ranking.

**Cold start:** usuário sem avaliações recebe os filmes mais populares, favorecendo os gêneros
declarados (`0,7·popularidade + 0,3·aderência aos gêneros`). Filme novo, sem avaliações, ainda aparece
via sinal de conteúdo. Filmes já avaliados nunca são recomendados.

**Estratégias** (`?strategy=`): `hybrid` (padrão), `cf`, `content`, `popular`.

## Decisões de design

* **Híbrido em vez de um único método.** CF é preciso mas falha em cold start e em itens novos; conteúdo
  cobre esses casos, mas é pouco diverso (só usa gêneros). A combinação com pesos configuráveis cobre
  as fraquezas de cada um.
* **Item-item em vez de usuário-usuário.** Mais estável e mais fácil de explicar ("parecido com X que
  você avaliou"), o que gera o campo `reason`. Para não materializar uma matriz 9,7 mil × 9,7 mil
  (~750 MB), as similaridades são calculadas **sob demanda** só entre os filmes do usuário e o catálogo
  (limitado aos 300 itens mais "opinativos" do perfil). Resultado: ~30 ms por recomendação.
* **SQLite em vez de Postgres.** O enunciado pede `docker-compose` "se necessário": para este volume de
  dados um serviço de banco separado só adicionaria complexidade. O compose usa um volume nomeado para
  persistir o banco. Trocar para Postgres exigiria apenas reimplementar `app/db.py`.
* **Retreino sob demanda.** O treino leva ~0,2 s; então cada escrita incrementa `Database.version` e o
  próximo pedido de recomendação retreina o modelo com os dados atuais. Novas notas e novos filmes
  passam a valer imediatamente, sem jobs em background.
* **Modelo desacoplado da API.** `HybridRecommender` não importa FastAPI nem SQLite, o que permite
  testá-lo isoladamente e avaliá-lo offline (`scripts/evaluate.py`).
* **Validação forte na borda.** Pydantic valida notas (0.5–5.0, passos de 0.5) e gêneros; gêneros
  desconhecidos em preferências retornam `422` listando os válidos; 404 para usuário/item inexistente.
* **Dockerfile multi-stage**: o estágio `test` instala pytest/httpx; o de produção roda como usuário
  não-root e tem `HEALTHCHECK`.

## Testes e avaliação

Os testes usam um dataset sintético (dois grupos de gosto: ação × romance), então são rápidos,
determinísticos e **não precisam de internet**.

```bash
pytest -v                                      # local
docker compose --profile test run --rm tests   # no Docker
```

| Arquivo | Tipo | O que cobre |
|---|---|---|
| `tests/test_recommender.py` | unitário | não repete itens vistos, fãs de ação/romance recebem o gênero certo, cold start, estratégias, `reason`, similares |
| `tests/test_db.py` | unitário | CRUD, upsert de nota, chaves estrangeiras, versão do cache, filtros |
| `tests/test_data_loader.py` | unitário | importação do formato MovieLens, falha de rede |
| `tests/test_api.py` | integração | todos os endpoints via `TestClient`: validações, 404/422, cold start → preferências, novas notas mudam as recomendações |

**Avaliação offline** (esconde 20% das avaliações de cada usuário e mede se o modelo recupera os filmes
bem avaliados): 

```bash
python scripts/evaluate.py --data-dir data --users 200 --k 10
```
Imprime Precision@K, Recall@K e HitRate@K para `popular`, `content`, `cf` e `hybrid`. treino: 93193 avaliações | usuários avaliados: 200 | K=10

estratégia      P@K      R@K  HitRate
hybrid       0.0548   0.0391   0.3299
cf           0.0726   0.0503   0.3756
content      0.0259   0.0141   0.1726
popular      0.0970   0.0541   0.4365
Vinicius ALves Soares
Arrthur Nogueira (use `--alpha` para testar outros).

## Estrutura do projeto

```
.
├── app/
│   ├── main.py           # FastAPI: rotas e ciclo de vida
│   ├── schemas.py        # modelos Pydantic (entrada/saída)
│   ├── recommender.py    # modelo híbrido (CF + conteúdo + popularidade)
│   ├── service.py        # mantém o modelo sincronizado com o banco
│   ├── db.py             # persistência SQLite
│   ├── data_loader.py    # download/importação do MovieLens
│   └── config.py         # configuração por variáveis de ambiente
├── scripts/              # download_data.py, evaluate.py
├── tests/                # unitários e de integração
├── Dockerfile            # multi-stage (test / runtime)
├── docker-compose.yml
└── requirements*.txt
```

## Limitações e melhorias futuras
* Roda com **um único worker** (o cache do modelo vive em memória do processo). Para escalar, mover o
  modelo para um serviço compartilhado ou retreinar via fila.
* O conteúdo usa só **gêneros**; incluir tags (`tags.csv`) ou ano melhoraria a diversidade.
* Sem autenticação: qualquer cliente pode criar usuários e notas.
* Possíveis evoluções: fatoração de matrizes (SVD/ALS), diversificação do ranking, paginação das
  recomendações.

## Licença do dataset
MovieLens © GroupLens Research. Uso para fins educacionais/pesquisa; veja o README do dataset.
