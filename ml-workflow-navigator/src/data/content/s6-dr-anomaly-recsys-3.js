// Stage 6 — F. Other problem categories: recommendation systems + learning to rank
export default {
  's6-recsys': {
    summary: 'Methods that suggest items a user is likely to want — from popularity baselines to matrix factorization and hybrids.',
    simple: 'Always start with the popularity baseline — it is surprisingly hard to beat. Use content-based filtering when you have good item descriptions or many new items (cold start), collaborative filtering (user/item KNN) when you have plenty of interaction history and want explainable "people who liked X also liked Y", matrix factorization or ALS for large sparse interaction data, and a hybrid to combine their strengths in production.',
    related: ['recommendation-systems', 'popularity-recommender', 'collaborative-filtering', 'matrix-factorization', 'hybrid-recommender'],
    next: ['recommendation-systems'],
  },

  'recommendation-systems': {
    summary: 'Systems that rank items (products, videos, jobs) for each user using item content, interaction history, or both.',
    simple: 'A recommender answers "out of thousands of items, which few should we show this user?". It learns from what users clicked, bought, rated or watched (interactions) and/or from item attributes (genre, price, description). Most real systems first generate a few hundred candidates cheaply and then rank them with a more careful model.',
    why: 'Catalogues are far bigger than any user can browse. Good recommendations raise engagement and revenue (a large share of views on streaming platforms come from recommendations) and help users discover long-tail items.',
    how: [
      'Define the goal and feedback type: explicit (ratings 1–5) or implicit (clicks, purchases, watch time — far more common, and "no interaction" does not mean "dislike").',
      'Build the user × item interaction matrix (usually > 99 % empty) plus user and item feature tables.',
      'Split by time: train on interactions before a cut-off date, test on interactions after it (random splits leak the future).',
      'Build a popularity baseline, then try content-based, collaborative filtering, matrix factorization/ALS, and hybrids.',
      'Evaluate offline with ranking metrics on held-out interactions: precision@k, recall@k, hit-rate@k, MAP@k, NDCG@k; plus RMSE only if predicting explicit ratings. Also check coverage, diversity and novelty.',
      'Handle cold start (new users/items) with content features or popularity.',
      'Validate online with A/B tests on CTR, conversion or revenue — offline gains do not always translate.',
    ],
    whenToUse: ['Large catalogue and many users', 'Logged interaction data (views, purchases, ratings)', 'Personalisation goals: engagement, conversion, retention'],
    whenToAvoid: ['Tiny catalogues where a curated list works', 'No interaction data and no item features', 'Recommendations with high stakes requiring strict fairness/explainability without the resources to audit'],
    pros: ['Directly drives engagement and revenue', 'Many methods from simple to sophisticated', 'Implicit feedback is abundant'],
    cons: ['Cold start for new users/items', 'Popularity bias and filter bubbles', 'Offline metrics can disagree with online results', 'Sparse data and feedback loops'],
    math: {
      formulas: [
        { label: 'Precision@k and Recall@k for a user', tex: String.raw`\text{P@}k=\frac{|R_k\cap T|}{k},\qquad \text{R@}k=\frac{|R_k\cap T|}{|T|}` },
        { label: 'NDCG@k', tex: String.raw`\text{DCG@}k=\sum_{i=1}^{k}\frac{2^{rel_i}-1}{\log_2(i+1)},\qquad \text{NDCG@}k=\frac{\text{DCG@}k}{\text{IDCG@}k}` },
      ],
      symbols: [['R_k', 'top-k recommended items'], ['T', 'items the user actually interacted with in the test period'], ['rel_i', 'relevance of the item at position i'], ['IDCG@k', 'DCG of the ideal ordering']],
    },
    example: 'An Indian OTT platform with 50 lakh users and 20,000 titles wants a "Recommended for you" row. A popularity baseline gives recall@10 = 0.08 on the next week\'s views; item-KNN 0.12; ALS 0.15; a LightGBM re-ranker over ALS candidates with user and title features reaches 0.18 and an A/B test shows +6 % watch time.',
    code: String.raw`import numpy as np
import pandas as pd

rng = np.random.RandomState(42)
n_users, n_items = 200, 50
taste = rng.normal(size=(n_users, 3)); item_f = rng.normal(size=(n_items, 3))
pop = np.linspace(1.5, -1.5, n_items)                      # some items more popular
logits = taste @ item_f.T + pop
R = (rng.rand(n_users, n_items) < 1 / (1 + np.exp(-(logits - 2)))).astype(int)   # implicit 0/1

# hold out 1 random interaction per user as "future"
train, test = R.copy(), {}
for u in range(n_users):
    pos = np.flatnonzero(R[u])
    if len(pos) >= 2:
        i = rng.choice(pos); train[u, i] = 0; test[u] = i

def hit_rate_at_k(score, k=10):
    hits = []
    for u, i in test.items():
        s = score[u].astype(float).copy(); s[train[u] == 1] = -np.inf   # do not recommend seen items
        hits.append(i in np.argsort(s)[::-1][:k])
    return np.mean(hits)

popularity = np.tile(train.sum(0), (n_users, 1))
norm = train / (np.linalg.norm(train, axis=0, keepdims=True) + 1e-9)
item_sim = norm.T @ norm; np.fill_diagonal(item_sim, 0)
item_knn = train @ item_sim
rand = rng.rand(n_users, n_items)
for name, s in [("random", rand), ("popularity", popularity), ("item-KNN", item_knn)]:
    print(f"{name:10s} HitRate@10 = {hit_rate_at_k(s):.3f}")`,
    output: 'Prints HitRate@10 for random (≈0.29), popularity (≈0.57) and item-KNN (≈0.76), illustrating leave-one-out offline evaluation and why every model must beat the popularity baseline.',
    pitfalls: [
      'Random train/test splits that let the model see the future.',
      'Recommending items the user already bought.',
      'Treating missing implicit interactions as explicit dislikes.',
      'Optimising RMSE when the product shows a top-10 list (use ranking metrics).',
      'Ignoring popularity bias: a model that just recommends bestsellers can look good offline.',
    ],
    related: ['popularity-recommender', 'content-based-filtering', 'collaborative-filtering', 'matrix-factorization', 'als', 'hybrid-recommender', 'ranking-metrics', 'learning-to-rank'],
    next: ['popularity-recommender', 'ranking-metrics'],
    nextText: 'Build the popularity baseline first and set up a time-based offline evaluation with ranking metrics.',
  },

  'popularity-recommender': {
    summary: 'Recommends the most popular (optionally recent, segment-specific) items the user has not seen — the essential baseline.',
    simple: 'The popularity recommender shows everyone the items most people interacted with recently, skipping ones they already have. It ignores personal taste, but it is cheap, robust and often surprisingly strong. Every fancier recommender must beat it to justify itself.',
    why: 'Without a baseline you cannot tell whether a complex model adds value. Popularity also solves cold start for brand-new users who have no history.',
    how: [
      'Choose a time window (e.g. last 7 or 30 days) so "popular" reflects current trends.',
      'Score each item by interaction count, unique users, or a weighted sum (purchase = 3, cart = 2, view = 1), optionally with time decay.',
      'Optionally compute popularity per segment (city, age band, device) for light personalisation.',
      'For each user, remove items already consumed and return the top-k.',
      'Evaluate on the next period with precision@k / recall@k / NDCG@k; report coverage (it will be low).',
    ],
    whenToUse: ['First baseline for any recommender project', 'Cold-start users', 'Trending / "bestsellers" sections', 'Fallback when personalised models fail'],
    whenToAvoid: ['As the only recommender for engaged users with long histories', 'When diversity and long-tail discovery matter'],
    pros: ['Trivial to build and explain', 'Robust, no training', 'Strong baseline offline', 'Handles new users'],
    cons: ['No personalisation', 'Rich-get-richer feedback loop', 'Very low catalogue coverage', 'Ignores niche tastes'],
    math: {
      formulas: [
        { label: 'Time-decayed popularity', tex: String.raw`\text{score}(i)=\sum_{(u,i,t)\in D} w_{\text{event}}\;e^{-\lambda\,(t_{\text{now}}-t)}` },
      ],
      symbols: [['w_event', 'weight of event type (view, cart, purchase)'], [String.raw`\lambda`, 'decay rate; higher favours recent interactions']],
    },
    example: 'A grocery app in Pune shows new users "Top 10 this week in your city": weighted by purchases in the last 7 days per city. It achieves recall@10 of 0.11 on first orders — the bar that a new personalised model must clear.',
    code: String.raw`import numpy as np
import pandas as pd

rng = np.random.RandomState(42)
items = [f"item_{i}" for i in range(30)]
weights = np.exp(-np.arange(30) / 6); weights /= weights.sum()          # long-tail popularity
events = pd.DataFrame({
    "user": rng.randint(0, 300, 6000),
    "item": rng.choice(items, 6000, p=weights),
    "day": rng.randint(0, 30, 6000),
    "event": rng.choice(["view", "cart", "purchase"], 6000, p=[0.7, 0.2, 0.1]),
})
train, test = events[events.day < 23], events[events.day >= 23]            # time-based split

w = {"view": 1, "cart": 2, "purchase": 3}
decay = np.exp(-0.1 * (22 - train.day))
pop = (train.event.map(w) * decay).groupby(train.item).sum().sort_values(ascending=False)

seen = train.groupby("user").item.apply(set)
truth = test.groupby("user").item.apply(set)

def recommend(user, k=5):
    s = seen.get(user, set())
    return [i for i in pop.index if i not in s][:k]

prec, rec = [], []
for u, t in truth.items():
    r = recommend(u)
    hits = len(set(r) & t)
    prec.append(hits / 5); rec.append(hits / len(t))
print("Top-5 popular items:", list(pop.index[:5]))
print(f"Precision@5={np.mean(prec):.3f}  Recall@5={np.mean(rec):.3f}")
print(f"Catalogue coverage: {len({i for u in truth.index for i in recommend(u)}) / len(items):.2f}")`,
    output: 'Prints the five most popular items, precision@5 ≈ 0.20 / recall@5 ≈ 0.27 on the last week, and catalogue coverage ≈ 0.63 — only because seen items are skipped; every user still gets almost the same short list, and the 11 least popular items are never shown.',
    pitfalls: ['Using all-time popularity (stale items dominate).', 'Not excluding already-purchased items.', 'Forgetting to report coverage/diversity alongside accuracy.'],
    related: ['recommendation-systems', 'baseline-model', 'collaborative-filtering', 'multi-armed-bandits'],
    next: ['content-based-filtering', 'collaborative-filtering'],
    nextText: 'Now try personalised methods and check that they beat this baseline on the same split.',
    mathConcepts: ['central-tendency'],
    algo: {
      tasks: ['recommendation'],
      family: 'other',
      principle: 'Rank items by (time-decayed, weighted) interaction counts and show the top unseen ones.',
      dataTypes: 'Interaction logs (user, item, timestamp, event type)',
      dataRequirements: 'Any amount of interaction data; no user history needed at prediction time',
      scaling: 'not-needed',
      scalingNote: 'It only counts interactions; no feature magnitudes are compared.',
      assumptions: ['What is popular now is relevant to most users'],
      hyperparams: [
        ['time window / decay', 'Too short → noisy, spiky rankings; too long → stale items dominate.'],
        ['event weights', 'Relative value of view/cart/purchase.'],
        ['segment', 'Granularity of popularity (global, city, category). Too fine → sparse, noisy counts.'],
      ],
      complexity: 'O(number of events) to count; O(k) per request',
      overfitting: 'None in the usual sense; risk of reinforcing popularity bias.',
      evaluation: 'Precision/recall/NDCG@k on a later time period, plus coverage and novelty.',
      trainSpeed: 5, predictSpeed: 5, interpretability: 5,
      library: 'pandas groupby / SQL',
    },
  },

  'content-based-filtering': {
    summary: 'Recommends items similar to those a user liked, using item attributes such as text, category, price or embeddings.',
    simple: 'Content-based filtering builds a profile of each item from its features (genre, description, brand, price band) and a profile of each user by averaging the items they liked. It then recommends items whose features are most similar to the user profile. It needs no other users\' data, so it works for brand-new items.',
    why: 'Collaborative methods cannot recommend items nobody has interacted with yet (item cold start). Content-based filtering can recommend a new arrival the moment its description is entered, and it can explain itself ("because you watched other thrillers").',
    how: [
      'Represent each item as a vector: TF-IDF of description, one-hot category/brand, scaled numeric attributes, or text embeddings.',
      'Build each user\'s profile: weighted average of the vectors of items they interacted with (weight by rating, recency or event type).',
      'Compute cosine similarity between the user profile and all candidate items.',
      'Remove already-seen items and return the top-k.',
      'Evaluate on held-out future interactions with precision@k / recall@k / NDCG@k; also measure diversity (content-based tends to be repetitive).',
    ],
    whenToUse: ['Rich item metadata or text', 'Frequent new items (news, job ads, real-estate listings)', 'Few users or sparse interactions', 'Need explainable recommendations'],
    whenToAvoid: ['Item features are poor or missing', 'You want serendipitous cross-genre discovery', 'Taste depends on quality signals not visible in features'],
    pros: ['No item cold-start problem', 'Works per user without other users\' data', 'Explainable via shared features', 'Simple to implement'],
    cons: ['Over-specialisation / filter bubble', 'Needs good feature engineering', 'New users still need some history', 'Cannot learn "people who liked X also liked Y" patterns'],
    math: {
      formulas: [
        { label: 'User profile', tex: String.raw`\mathbf p_u=\frac{\sum_{i\in I_u} r_{ui}\,\mathbf x_i}{\sum_{i\in I_u} r_{ui}}` },
        { label: 'Cosine similarity score', tex: String.raw`\operatorname{score}(u,j)=\cos(\mathbf p_u,\mathbf x_j)=\frac{\mathbf p_u\cdot\mathbf x_j}{\lVert\mathbf p_u\rVert\,\lVert\mathbf x_j\rVert}` },
      ],
      symbols: [[String.raw`\mathbf x_i`, 'feature vector of item i'], ['I_u', 'items user u interacted with'], ['r_{ui}', 'interaction weight / rating']],
    },
    example: 'A job portal posts 5,000 new jobs daily — none have applications yet. TF-IDF on job titles + skills and one-hot city builds item vectors; a candidate\'s profile is the average of jobs they applied to. New "Data Analyst, SQL, Python — Hyderabad" postings immediately reach matching candidates.',
    code: String.raw`import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

movies = pd.DataFrame({
    "title": ["Drishyam", "Kahaani", "Andhadhun", "3 Idiots", "Hera Pheri", "Chupke Chupke",
              "Lagaan", "Chak De India", "Dangal", "Talaash"],
    "tags": ["thriller crime mystery family", "thriller mystery kolkata", "thriller crime dark comedy",
             "comedy college drama", "comedy cult", "comedy classic",
             "sports cricket drama period", "sports hockey drama", "sports wrestling drama biopic",
             "thriller mystery crime noir"],
})
X = TfidfVectorizer().fit_transform(movies.tags)               # item feature vectors

liked = {"Drishyam": 5, "Kahaani": 4}                          # user history with ratings
idx = [movies.index[movies.title == t][0] for t in liked]
w = np.array(list(liked.values()), dtype=float)
profile = np.asarray((X[idx].multiply(w[:, None])).sum(0) / w.sum())

scores = cosine_similarity(profile, X).ravel()
scores[idx] = -1                                               # don't recommend seen movies
top = scores.argsort()[::-1][:3]
print(movies.assign(score=scores.round(2)).iloc[top][["title", "tags", "score"]].to_string(index=False))`,
    output: 'Recommends Talaash and Andhadhun (thriller/mystery/crime tags) above comedies and sports dramas for a user who liked Drishyam and Kahaani.',
    pitfalls: ['Unscaled numeric features (price in ₹ swamps one-hot genres).', 'Recommending near-duplicates (same item in another size/colour).', 'No diversity control — users see the same genre forever.'],
    related: ['recommendation-systems', 'tf-idf', 'sentence-embeddings', 'hybrid-recommender', 'knn'],
    next: ['collaborative-filtering', 'hybrid-recommender'],
    nextText: 'Add collaborative signals or combine both in a hybrid to escape the filter bubble.',
    mathConcepts: ['dot-product', 'norms', 'central-tendency'],
    algo: {
      tasks: ['recommendation'],
      family: 'instance',
      principle: 'Score items by similarity between their feature vectors and a profile built from the user\'s liked items.',
      dataTypes: 'Item attributes: text (TF-IDF/embeddings), categories (one-hot), numeric attributes',
      dataRequirements: 'Good item metadata; a few interactions per user',
      scaling: 'required',
      scalingNote: 'Cosine/Euclidean similarity mixes features; numeric attributes must be scaled so they do not dominate text and category features.',
      assumptions: ['User taste is reflected in item features', 'Past preferences predict future ones'],
      hyperparams: [
        ['feature representation', 'TF-IDF vs embeddings vs metadata; determines what "similar" means.'],
        ['feature weights', 'Relative importance of text vs category vs price.'],
        ['k / similarity threshold', 'How many items to return; diversity re-ranking strength.'],
      ],
      complexity: 'O(n_items·d) per user for brute-force similarity; approximate nearest neighbours for large catalogues',
      overfitting: 'Over-specialisation rather than classical overfitting.',
      evaluation: 'Precision/recall/NDCG@k on future interactions, intra-list diversity, coverage, and online CTR.',
      trainSpeed: 5, predictSpeed: 4, interpretability: 5,
      library: 'sklearn TfidfVectorizer + cosine_similarity / NearestNeighbors',
    },
  },

  'collaborative-filtering': {
    summary: 'Neighbourhood-based recommender: "users like you liked…" (user-KNN) or "people who liked this also liked…" (item-KNN).',
    simple: 'Collaborative filtering uses only the interaction matrix. User-based CF finds users with similar histories and recommends what they liked. Item-based CF finds items that tend to be liked by the same people and recommends items similar to what you already liked. No item descriptions are needed — the crowd\'s behaviour defines similarity.',
    why: 'Item features often miss what makes people like things (quality, style, mood). Collaborative signals capture these hidden patterns automatically and enable cross-genre discovery.',
    how: [
      'Build the user × item matrix R (ratings or implicit 0/1/counts).',
      'For explicit ratings, mean-centre each user\'s ratings to remove harsh/lenient rater bias.',
      'Compute similarity between items (item-KNN) or users (user-KNN) with cosine or Pearson correlation on co-rated entries.',
      'For each target (u, i): predicted score = similarity-weighted average of u\'s ratings on the k most similar items to i (item-KNN), or of neighbours\' ratings on i (user-KNN).',
      'Rank unseen items by predicted score and return the top-k.',
      'Evaluate RMSE on held-out ratings (explicit) and precision/recall/NDCG@k on held-out interactions.',
    ],
    whenToUse: ['Plenty of interaction history', 'Explainable recommendations ("because you bought X")', 'Item-KNN for stable catalogues (item similarities change slowly and can be precomputed)'],
    whenToAvoid: ['New users or items (cold start)', 'Extremely sparse matrices (few co-ratings → unreliable similarities)', 'Millions of users with user-KNN (expensive)'],
    pros: ['Simple and explainable', 'No item features required', 'Item-KNN is fast at serving time and strong in practice'],
    cons: ['Cold start', 'Popularity bias', 'Similarities unreliable with sparse data', 'Memory heavy for large user-user matrices'],
    math: {
      formulas: [
        { label: 'Cosine item similarity', tex: String.raw`\operatorname{sim}(i,j)=\frac{\sum_u r_{ui}r_{uj}}{\sqrt{\sum_u r_{ui}^2}\sqrt{\sum_u r_{uj}^2}}` },
        { label: 'Item-KNN prediction', tex: String.raw`\hat r_{ui}=\bar r_u+\frac{\sum_{j\in N_k(i)\cap I_u}\operatorname{sim}(i,j)\,(r_{uj}-\bar r_u)}{\sum_{j\in N_k(i)\cap I_u}|\operatorname{sim}(i,j)|}` },
      ],
      symbols: [['r_{ui}', 'rating/interaction of user u with item i'], [String.raw`\bar r_u`, 'user u\'s mean rating'], ['N_k(i)', 'k items most similar to i'], ['I_u', 'items rated by u']],
    },
    example: 'An online bookstore uses item-KNN: customers who bought "Atomic Habits" also bought "Deep Work" and "The Psychology of Money". Similarities are recomputed nightly over 3 million orders and served as "Frequently bought by readers like you".',
    code: String.raw`import numpy as np
from sklearn.neighbors import NearestNeighbors

rng = np.random.RandomState(42)
n_users, n_items = 300, 40
P, Q = rng.normal(size=(n_users, 3)), rng.normal(size=(n_items, 3))
full = np.clip(np.round(3 + P @ Q.T + rng.normal(0, 0.5, (n_users, n_items))), 1, 5)
mask = rng.rand(n_users, n_items) < 0.3                       # 30% of ratings observed
test_mask = mask & (rng.rand(n_users, n_items) < 0.2)
train_mask = mask & ~test_mask
R = np.where(train_mask, full, 0.0)

user_mean = R.sum(1) / np.maximum(train_mask.sum(1), 1)
Rc = np.where(train_mask, R - user_mean[:, None], 0.0)        # mean-centred ratings

k = 10
nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(Rc.T)   # item vectors = columns
_, nbrs = nn.kneighbors(Rc.T)
norms = np.linalg.norm(Rc, axis=0) + 1e-9
sim = (Rc.T @ Rc) / np.outer(norms, norms)

def predict(u, i):
    neigh = [j for j in nbrs[i][1:] if train_mask[u, j]]
    if not neigh:
        return user_mean[u]
    w = sim[i, neigh]
    return user_mean[u] + (w @ Rc[u, neigh]) / (np.abs(w).sum() + 1e-9)

us, its = np.nonzero(test_mask)
pred = np.array([predict(u, i) for u, i in zip(us, its)])
rmse_knn = np.sqrt(np.mean((np.clip(pred, 1, 5) - full[us, its]) ** 2))
rmse_mean = np.sqrt(np.mean((user_mean[us] - full[us, its]) ** 2))
print(f"Test RMSE  user-mean baseline: {rmse_mean:.3f}   item-KNN: {rmse_knn:.3f}")
print("Items most similar to item 0:", nbrs[0][1:6].tolist())`,
    output: 'Item-KNN achieves a lower test RMSE than the per-user mean baseline, and prints the five items most similar to item 0.',
    pitfalls: ['Not mean-centring explicit ratings.', 'Treating unobserved entries as zero ratings when computing similarity on raw (uncentred) explicit data.', 'Trusting similarities computed from only 1–2 co-ratings (apply shrinkage or a minimum overlap).', 'User-KNN on millions of users without approximate nearest neighbours.'],
    related: ['recommendation-systems', 'knn', 'matrix-factorization', 'content-based-filtering', 'correlation'],
    next: ['matrix-factorization', 'ranking-metrics'],
    nextText: 'Try matrix factorization, which handles sparsity better, and compare with ranking metrics.',
    mathConcepts: ['dot-product', 'norms', 'correlation', 'central-tendency'],
    algo: {
      tasks: ['recommendation'],
      family: 'instance',
      principle: 'Predict a user\'s interest in an item from similar users\' or similar items\' interactions (k-nearest neighbours on the interaction matrix).',
      dataTypes: 'User–item interaction matrix (explicit ratings or implicit counts)',
      dataRequirements: 'Enough co-interactions: typically ≥ 10–20 interactions per user/item',
      scaling: 'recommended',
      scalingNote: 'Mean-centring each user\'s ratings removes rater bias; for implicit counts, log-scaling or normalisation prevents heavy users from dominating similarities.',
      assumptions: ['Users who agreed in the past agree in the future', 'Item similarity is stable over time'],
      hyperparams: [
        ['k (neighbours)', 'Too small → noisy predictions; too large → dilutes with weakly similar items.'],
        ['similarity', 'Cosine, adjusted cosine, Pearson, Jaccard (implicit).'],
        ['shrinkage / min overlap', 'Down-weights similarities computed from few co-ratings.'],
      ],
      complexity: 'Item-item similarity O(n_items²·avg_users_per_item); prediction O(k)',
      overfitting: 'Small k and unshrunk similarities overfit noise in sparse data.',
      evaluation: 'RMSE/MAE on held-out explicit ratings; precision/recall/HitRate/NDCG@k on time-split interactions; coverage.',
      trainSpeed: 3, predictSpeed: 4, interpretability: 4,
      library: 'sklearn.neighbors.NearestNeighbors / numpy; surprise.KNNBasic',
    },
  },

  'matrix-factorization': {
    summary: 'Learns a low-dimensional vector for every user and item so that their dot product predicts the rating; trained with regularised SGD.',
    simple: 'Matrix factorization assumes taste can be described by a few hidden factors (e.g. "likes action", "prefers regional cinema"). It learns a short vector for each user and for each item so that multiplying them reproduces the known ratings. The same vectors then predict the missing ratings. This is the approach that won the Netflix Prize.',
    why: 'Neighbourhood methods struggle when the matrix is 99 % empty. Factorization compresses everything into dense latent vectors that generalise across users and items with few overlapping ratings.',
    how: [
      'Collect observed ratings r_ui (explicit) — for implicit data see ALS.',
      'Initialise user vectors p_u and item vectors q_i (k dimensions, small random numbers) and biases b_u, b_i.',
      'Prediction: r̂_ui = μ + b_u + b_i + p_u·q_i.',
      'Loss: squared error over observed ratings plus L2 penalty λ(‖p_u‖² + ‖q_i‖² + b_u² + b_i²) to avoid overfitting.',
      'Minimise with SGD: for each observed rating, compute the error e = r − r̂ and nudge p_u, q_i, b_u, b_i along the gradient.',
      'Tune k, λ, learning rate and epochs on a validation set (RMSE); then rank unseen items per user by r̂.',
      'Quick alternative: TruncatedSVD on a mean-filled matrix — simpler but treats missing values as known.',
    ],
    whenToUse: ['Large sparse explicit-rating matrices', 'You want compact user/item embeddings reusable elsewhere', 'Better accuracy than neighbourhood CF'],
    whenToAvoid: ['Cold-start items/users without side features', 'Implicit feedback with huge matrices (ALS is better suited)', 'Need per-recommendation explanations'],
    pros: ['Handles sparsity well', 'Compact embeddings', 'Strong accuracy; biases capture rater/item effects', 'Fast prediction (one dot product)'],
    cons: ['Latent factors are not interpretable', 'Cold start', 'Needs tuning (k, λ, lr)', 'SGD training is sequential and sensitive to learning rate'],
    math: {
      formulas: [
        { label: 'Prediction', tex: String.raw`\hat r_{ui}=\mu+b_u+b_i+\mathbf p_u^\top\mathbf q_i` },
        { label: 'Regularised objective', tex: String.raw`\min_{P,Q,b}\sum_{(u,i)\in\Omega}\big(r_{ui}-\hat r_{ui}\big)^2+\lambda\Big(\lVert\mathbf p_u\rVert^2+\lVert\mathbf q_i\rVert^2+b_u^2+b_i^2\Big)` },
        { label: 'SGD updates', tex: String.raw`e_{ui}=r_{ui}-\hat r_{ui};\quad \mathbf p_u\leftarrow\mathbf p_u+\eta(e_{ui}\mathbf q_i-\lambda\mathbf p_u);\quad \mathbf q_i\leftarrow\mathbf q_i+\eta(e_{ui}\mathbf p_u-\lambda\mathbf q_i)` },
      ],
      symbols: [[String.raw`\Omega`, 'set of observed (user, item) pairs'], [String.raw`\mathbf p_u,\ \mathbf q_i`, 'k-dimensional user and item factor vectors'], [String.raw`\mu`, 'global mean rating'], ['b_u, b_i', 'user and item biases'], [String.raw`\lambda`, 'L2 regularisation strength'], [String.raw`\eta`, 'learning rate']],
      notes: 'Only observed entries enter the loss — unlike classical SVD, which needs a complete matrix.',
    },
    example: 'A food-delivery app has 2 million users rating restaurants 1–5 (0.5 % of the matrix filled). Biased MF with k = 32 and λ = 0.05 cuts validation RMSE from 1.02 (bias-only) to 0.89 and the restaurant vectors are reused to find "similar restaurants".',
    code: String.raw`import numpy as np
from sklearn.decomposition import TruncatedSVD

rng = np.random.RandomState(42)
n_users, n_items, k_true = 300, 60, 3
P0, Q0 = rng.normal(size=(n_users, k_true)), rng.normal(size=(n_items, k_true))
full = np.clip(3 + 0.7 * P0 @ Q0.T + rng.normal(0, 0.3, (n_users, n_items)), 1, 5)
obs = np.argwhere(rng.rand(n_users, n_items) < 0.15)          # 15% observed
rng.shuffle(obs)
split = int(0.8 * len(obs)); train, test = obs[:split], obs[split:]
mu = full[train[:, 0], train[:, 1]].mean()

def rmse(pred_fn, pairs):
    return np.sqrt(np.mean([(pred_fn(u, i) - full[u, i]) ** 2 for u, i in pairs]))

# --- biased MF with SGD ---
k, lr, lam = 5, 0.01, 0.1
P, Q = 0.1 * rng.normal(size=(n_users, k)), 0.1 * rng.normal(size=(n_items, k))
bu, bi = np.zeros(n_users), np.zeros(n_items)
for epoch in range(60):
    for u, i in train[rng.permutation(len(train))]:
        e = full[u, i] - (mu + bu[u] + bi[i] + P[u] @ Q[i])
        bu[u] += lr * (e - lam * bu[u]); bi[i] += lr * (e - lam * bi[i])
        P[u], Q[i] = P[u] + lr * (e * Q[i] - lam * P[u]), Q[i] + lr * (e * P[u] - lam * Q[i])
mf = lambda u, i: mu + bu[u] + bi[i] + P[u] @ Q[i]

# --- quick alternative: TruncatedSVD on a mean-filled matrix ---
M = np.full((n_users, n_items), mu); M[train[:, 0], train[:, 1]] = full[train[:, 0], train[:, 1]]
svd = TruncatedSVD(n_components=3, random_state=42).fit(M - mu)
recon = svd.inverse_transform(svd.transform(M - mu)) + mu

print(f"Test RMSE  global mean: {rmse(lambda u, i: mu, test):.3f}")
print(f"Test RMSE  TruncatedSVD (mean-filled): {rmse(lambda u, i: recon[u, i], test):.3f}")
print(f"Test RMSE  biased MF (SGD): {rmse(mf, test):.3f}")
u = 0; scores = np.array([mf(u, i) for i in range(n_items)])
scores[train[train[:, 0] == u, 1]] = -np.inf
print("Top-5 recommendations for user 0:", np.argsort(scores)[::-1][:5].tolist())`,
    output: 'Test RMSE: global mean ≈ 1.02, TruncatedSVD on a mean-filled matrix ≈ 0.93, biased MF with SGD ≈ 0.84 (best); then prints user 0\'s top-5 unseen items.',
    pitfalls: ['No regularisation → perfect training fit, poor test RMSE.', 'Filling missing ratings with 0 before SVD (treats "unknown" as "hated").', 'Evaluating only RMSE when the product shows top-k lists.', 'Learning rate too high → divergence (NaNs).'],
    related: ['als', 'collaborative-filtering', 'truncated-svd', 'recommendation-systems', 'l2-regularization'],
    next: ['als', 'hyperparameter-tuning'],
    nextText: 'Tune k and λ on a validation split; for implicit feedback at scale, move to ALS.',
    mathConcepts: ['svd-math', 'dot-product', 'stochastic-gradient-descent', 'l2-regularization', 'loss-functions'],
    algo: {
      tasks: ['recommendation'],
      family: 'decomposition',
      principle: 'Approximate the observed rating matrix by the product of low-rank user and item factor matrices with L2 regularisation.',
      dataTypes: 'Explicit user–item ratings (sparse)',
      dataRequirements: 'Thousands of users/items with sparse ratings; a handful of ratings per user minimum',
      scaling: 'not-needed',
      scalingNote: 'Ratings share one scale; the global mean and bias terms handle offsets.',
      assumptions: ['Preferences are driven by a few latent factors', 'Missing ratings are missing at random (often violated)'],
      hyperparams: [
        ['k (factors)', 'Too low → underfits taste; too high → overfits sparse users.'],
        ['lambda (regularisation)', 'Too low → overfitting; too high → all predictions collapse to biases.'],
        ['learning rate / epochs', 'Too high → divergence; too few epochs → underfit.'],
      ],
      complexity: 'O(epochs·|Ω|·k) training; O(k) per prediction',
      overfitting: 'High without λ, especially for users with few ratings; use early stopping on validation RMSE.',
      evaluation: 'RMSE/MAE on held-out ratings; precision/recall/NDCG@k for top-k lists; time-based splits.',
      trainSpeed: 3, predictSpeed: 5, interpretability: 2,
      library: 'numpy SGD; surprise.SVD; sklearn TruncatedSVD (approximation)',
    },
  },

  als: {
    summary: 'Matrix factorization trained by alternating closed-form least-squares solves for users and items — the standard for large implicit-feedback data.',
    simple: 'Solving for user and item vectors at the same time is hard, but if you freeze the item vectors, finding the best user vectors is just a ridge regression with a closed-form answer — and vice versa. ALS alternates between these two easy steps. Its implicit-feedback version treats every user–item pair as a "preference" (interacted or not) with a confidence that grows with the number of interactions.',
    why: 'Implicit data (clicks, plays, purchases) has no negative labels and billions of cells. ALS handles all cells efficiently, parallelises perfectly across users/items, and is the workhorse in Spark MLlib and the `implicit` library.',
    how: [
      'Build the implicit matrix of counts c_ui; preference p_ui = 1 if c_ui > 0 else 0; confidence C_ui = 1 + α·c_ui.',
      'Initialise item factors Y randomly.',
      'User step: with Y fixed, solve for each user x_u = (Yᵀ C_u Y + λI)⁻¹ Yᵀ C_u p_u — an independent ridge regression per user.',
      'Item step: with X fixed, solve for each item y_i with the analogous formula.',
      'Repeat 10–20 iterations; loss decreases monotonically.',
      'Score user u on item i by x_u·y_i, drop seen items and return top-k.',
      'Evaluate with precision@k / recall@k / MAP@k / NDCG@k on a time-based hold-out.',
    ],
    whenToUse: ['Large implicit-feedback data (views, plays, purchases)', 'Distributed training (Spark)', 'Need user/item embeddings for candidate generation'],
    whenToAvoid: ['Small explicit-rating data (SGD MF or KNN is simpler)', 'Strong cold-start requirements without side features', 'You need features like context, time or price in the model (use LightGBM re-ranking or factorization machines)'],
    pros: ['Closed-form steps — stable, no learning rate', 'Embarrassingly parallel', 'Handles implicit feedback with confidence weighting', 'Fast convergence (few iterations)'],
    cons: ['Each step inverts a k×k matrix per user/item (k must stay moderate)', 'Cold start', 'α and λ need tuning', 'Latent factors not interpretable'],
    math: {
      formulas: [
        { label: 'Implicit ALS objective', tex: String.raw`\min_{X,Y}\sum_{u,i}C_{ui}\big(p_{ui}-\mathbf x_u^\top\mathbf y_i\big)^2+\lambda\Big(\sum_u\lVert\mathbf x_u\rVert^2+\sum_i\lVert\mathbf y_i\rVert^2\Big)` },
        { label: 'Confidence', tex: String.raw`C_{ui}=1+\alpha\,c_{ui},\qquad p_{ui}=\mathbb 1[c_{ui}>0]` },
        { label: 'Closed-form user update', tex: String.raw`\mathbf x_u=\big(Y^\top C^{u}Y+\lambda I\big)^{-1}Y^\top C^{u}\mathbf p_u` },
        { label: 'Closed-form item update', tex: String.raw`\mathbf y_i=\big(X^\top C^{i}X+\lambda I\big)^{-1}X^\top C^{i}\mathbf p_i` },
      ],
      symbols: [['c_{ui}', 'raw interaction count'], [String.raw`\alpha`, 'confidence scaling'], ['C^u', 'diagonal matrix of confidences for user u'], [String.raw`\lambda`, 'L2 regularisation'], [String.raw`\mathbf x_u,\ \mathbf y_i`, 'user and item factors']],
      notes: 'Each sub-problem is a weighted ridge regression, so its optimum is exact — ALS is block coordinate descent.',
    },
    example: 'A music streaming app with 1 crore users and 30 lakh songs uses Spark ALS (k = 64, α = 40) on 90 days of play counts to generate 500 candidate songs per user nightly; a LightGBM ranker then orders them for the home screen.',
    code: String.raw`import numpy as np

rng = np.random.RandomState(42)
n_users, n_items, k = 150, 80, 8
ug, ig = rng.randint(0, 5, n_users), rng.randint(0, 5, n_items)   # hidden taste groups (e.g. genres)
counts = rng.poisson(np.where(ug[:, None] == ig[None, :], 1.2, 0.05))   # implicit play counts
test = np.zeros_like(counts)
for u in range(n_users):                                       # hold out one played item per user
    played = np.flatnonzero(counts[u])
    if len(played) > 1:
        i = rng.choice(played); test[u, i] = 1; counts[u, i] = 0

alpha, lam = 20.0, 0.1
Pref = (counts > 0).astype(float); Conf = 1 + alpha * counts
X, Y = 0.1 * rng.normal(size=(n_users, k)), 0.1 * rng.normal(size=(n_items, k))

def solve(fixed, conf, pref):
    out = np.zeros((conf.shape[0], k))
    FtF = fixed.T @ fixed
    for r in range(conf.shape[0]):
        c = conf[r]
        A = FtF + fixed.T @ ((c - 1)[:, None] * fixed) + lam * np.eye(k)   # Y^T C_u Y + lam I
        out[r] = np.linalg.solve(A, fixed.T @ (c * pref[r]))
    return out

for it in range(10):
    X = solve(Y, Conf, Pref)          # users, items fixed (closed form)
    Y = solve(X, Conf.T, Pref.T)      # items, users fixed (closed form)
    loss = (Conf * (Pref - X @ Y.T) ** 2).sum() + lam * ((X ** 2).sum() + (Y ** 2).sum())
    if it in (0, 4, 9):
        print(f"iter {it + 1:2d}  loss={loss:,.0f}")

scores = X @ Y.T; scores[counts > 0] = -np.inf
top10 = np.argsort(scores, axis=1)[:, ::-1][:, :10]
users = np.flatnonzero(test.sum(1))
hr = np.mean([test[u, top10[u]].sum() > 0 for u in users])
pop = np.argsort(-(counts > 0).sum(0))
hr_pop = np.mean([test[u, [i for i in pop if counts[u, i] == 0][:10]].sum() > 0 for u in users])
print(f"HitRate@10  ALS={hr:.3f}  popularity={hr_pop:.3f}")`,
    output: 'Shows the weighted loss falling quickly (≈9,100 → ≈2,900 in 10 iterations) and HitRate@10 ≈ 0.75 for ALS versus ≈ 0.21 for the popularity baseline on held-out plays.',
    pitfalls: ['Treating zeros as true negatives with full confidence (use the confidence weighting).', 'α too high → overweights heavy users; too low → ignores repeated plays.', 'Random rather than time-based evaluation splits.', 'Forgetting to filter already-consumed items.'],
    related: ['matrix-factorization', 'collaborative-filtering', 'recommendation-systems', 'ridge-regression', 'hybrid-recommender'],
    next: ['learning-to-rank', 'ranking-metrics'],
    nextText: 'Use ALS for candidate generation, then re-rank candidates with a learning-to-rank model and evaluate with NDCG@k.',
    advanced: 'The trick Yᵀ C_u Y = YᵀY + Yᵀ(C_u − I)Y makes each user solve cost O(k²·n_u + k³), where n_u is that user\'s number of interactions, instead of O(k²·n_items). Libraries: `implicit.als.AlternatingLeastSquares` (CPU/GPU) and `pyspark.ml.recommendation.ALS(implicitPrefs=True)`.',
    mathConcepts: ['matrix-inverse', 'l2-regularization', 'dot-product', 'loss-functions', 'matrix-multiplication'],
    algo: {
      tasks: ['recommendation'],
      family: 'decomposition',
      principle: 'Factorise the (confidence-weighted) interaction matrix by alternately solving closed-form ridge regressions for user and item factors.',
      dataTypes: 'Implicit interaction counts (plays, clicks, purchases); also explicit ratings',
      dataRequirements: 'Thousands to billions of interactions; scales horizontally with Spark',
      scaling: 'not-needed',
      scalingNote: 'Counts enter through the confidence weights; tune α (or log-scale counts) instead of standard scaling.',
      assumptions: ['Low-rank latent preference structure', 'More interactions = more confidence in preference'],
      hyperparams: [
        ['factors (k)', 'Too low → underfit; too high → overfit and slower k×k solves.'],
        ['regularization (λ)', 'Too low → overfitting; too high → bland, popularity-like recommendations.'],
        ['alpha', 'Confidence scaling for counts. Too low ignores repeated interactions; too high lets heavy users dominate.'],
        ['iterations', '10–20 usually enough.'],
      ],
      complexity: 'Per iteration O(|Ω|·k² + (n_users + n_items)·k³)',
      overfitting: 'Controlled by λ and k; check validation ranking metrics per iteration.',
      evaluation: 'Precision/recall/MAP/NDCG@k and HitRate on time-based held-out interactions; coverage; online A/B tests.',
      trainSpeed: 4, predictSpeed: 5, interpretability: 2,
      library: 'implicit.als.AlternatingLeastSquares; pyspark.ml.recommendation.ALS; numpy',
    },
  },

  'hybrid-recommender': {
    summary: 'Combines collaborative, content-based and popularity signals (by blending, switching or a learned ranker) to get the best of each.',
    simple: 'Each recommender has a blind spot: collaborative filtering fails for new items, content-based filtering gets repetitive, popularity is not personal. A hybrid combines them — for example by averaging their normalised scores, switching to content-based for new items, or feeding all their scores as features into a learning-to-rank model. Almost every production recommender is a hybrid.',
    why: 'Real catalogues contain new items, new users and power users at the same time. A single method cannot serve all of them well; combining methods improves accuracy, coverage and robustness.',
    how: [
      'Build component recommenders: popularity, content-based, collaborative / MF / ALS.',
      'Pick a combination strategy: weighted (score = Σ w_m · normalised score_m), switching (rule-based: e.g. content-based if the item has < 20 interactions), or feature-level / two-stage (components generate candidates; a ranker such as LightGBM combines their scores with user and item features).',
      'Normalise component scores (rank or min-max per user) before blending.',
      'Tune weights or train the ranker on a validation period.',
      'Evaluate each component and the hybrid on the same time-based split with precision/recall/NDCG@k, separately for cold-start and warm users.',
    ],
    whenToUse: ['Production systems with mixed cold-start and warm users/items', 'Each component has complementary strengths', 'Enough engineering capacity to maintain several models'],
    whenToAvoid: ['Early prototyping — start with one simple method', 'When one component already dominates on all segments'],
    pros: ['Handles cold start and warm users together', 'Usually the most accurate', 'Flexible — can add business rules (diversity, stock, margin)'],
    cons: ['More complexity and maintenance', 'Harder to debug and explain', 'Weights/ranker can overfit the validation period'],
    math: {
      formulas: [
        { label: 'Weighted hybrid', tex: String.raw`s_{\text{hyb}}(u,i)=\sum_{m=1}^{M}w_m\,\tilde s_m(u,i),\qquad \sum_m w_m=1` },
        { label: 'Switching hybrid', tex: String.raw`s(u,i)=\begin{cases}s_{\text{content}}(u,i) & n_i<\tau\\ s_{\text{CF}}(u,i) & \text{otherwise}\end{cases}` },
      ],
      symbols: [[String.raw`\tilde s_m`, 'normalised score of component m'], ['w_m', 'blend weight'], ['n_i', 'number of interactions of item i'], [String.raw`\tau`, 'cold-start threshold']],
    },
    example: 'A fashion e-commerce site adds 3,000 new products daily. Its hybrid uses content-based similarity (image embeddings + category + price band) for items with < 50 views, ALS for established items, and a LightGBM ranker that combines both scores with price, discount and user-affinity features. Recall@20 rises from 0.21 (ALS alone) to 0.27, and new-item click share doubles.',
    code: String.raw`import numpy as np

rng = np.random.RandomState(42)
n_users, n_items = 200, 60
item_genre = rng.randint(0, 4, n_items)
item_feat = np.eye(4)[item_genre] + 0.3 * rng.rand(n_items, 4)      # content features
user_pref = rng.dirichlet(np.ones(4) * 0.5, n_users)
quality = rng.normal(0, 1, n_items)                                 # hidden quality, visible only via interactions
logits = 4 * user_pref @ np.eye(4)[item_genre].T + quality - 3
R = (rng.rand(n_users, n_items) < 1 / (1 + np.exp(-logits))).astype(float)

new_items = np.arange(50, 60)                                       # 10 brand-new items: no history yet
train, test = R.copy(), {}
train[:, new_items] = 0
for u in range(n_users):
    pos = np.flatnonzero(R[u])
    if len(pos) > 1:
        i = rng.choice(pos); train[u, i] = 0; test[u] = i

# component 1: content-based (user profile vs item features)
prof = train @ item_feat / (train.sum(1, keepdims=True) + 1e-9)
content = (prof @ item_feat.T) / (np.linalg.norm(prof, axis=1, keepdims=True) * np.linalg.norm(item_feat, axis=1) + 1e-9)
# component 2: item-KNN collaborative filtering
nrm = train / (np.linalg.norm(train, axis=0, keepdims=True) + 1e-9)
S = nrm.T @ nrm; np.fill_diagonal(S, 0)
cf = train @ S

def minmax(s):
    lo, hi = s.min(1, keepdims=True), s.max(1, keepdims=True)
    return (s - lo) / (hi - lo + 1e-9)

def recall_at_k(score, k=10):
    hits = []
    for u, i in test.items():
        s = score[u].copy(); s[train[u] == 1] = -np.inf
        hits.append(i in np.argsort(s)[::-1][:k])
    return np.mean(hits)

cold = np.zeros(n_items, bool); cold[new_items] = True
print(f"test cases whose held-out item is new: {sum(cold[i] for i in test.values())}/{len(test)}")
print(f"content-only        Recall@10={recall_at_k(content):.3f}")
print(f"CF-only             Recall@10={recall_at_k(cf):.3f}")
for w in [0.2, 0.5]:
    print(f"weighted w={w}      Recall@10={recall_at_k(w * minmax(content) + (1 - w) * minmax(cf)):.3f}")
switch = np.where(cold, minmax(content), minmax(cf))          # content for new items, CF otherwise
print(f"switching           Recall@10={recall_at_k(switch):.3f}")`,
    output: 'With 10 brand-new items (40 of 200 test cases), CF-only reaches Recall@10 ≈ 0.55 and content-only ≈ 0.41; naive weighted blends do not help, but the switching hybrid (content for new items, CF otherwise) is best at ≈ 0.56 — the gain comes exactly from the cold-start cases.',
    pitfalls: ['Blending raw scores on different scales (normalise first).', 'Tuning blend weights on the test set.', 'Not evaluating cold-start and warm segments separately — the overall average hides where each component helps.'],
    related: ['content-based-filtering', 'collaborative-filtering', 'als', 'learning-to-rank', 'stacking', 'blending'],
    next: ['learning-to-rank', 'ab-testing'],
    nextText: 'Replace hand-tuned weights with a learned ranker, then confirm the gain with an online A/B test.',
    mathConcepts: ['dot-product', 'norms'],
    algo: {
      tasks: ['recommendation'],
      family: 'ensemble',
      principle: 'Combine scores or candidates from several recommenders by weighting, switching, or a learned ranking model.',
      dataTypes: 'Interactions + item/user features (text, categories, numeric)',
      dataRequirements: 'Whatever the components need; a validation period to tune the combination',
      scaling: 'required',
      scalingNote: 'Component scores live on different scales and must be normalised (min-max or rank) before blending.',
      assumptions: ['Components make different, complementary errors'],
      hyperparams: [
        ['blend weights', 'Too much weight on one component reproduces its weaknesses.'],
        ['switching threshold τ', 'Interactions needed before trusting CF. Too low → poor CF for new items; too high → under-uses CF.'],
        ['ranker hyperparameters', 'When using a learned combiner (see LambdaMART).'],
      ],
      complexity: 'Sum of the components plus the combiner',
      overfitting: 'Weights or ranker can overfit a validation period; validate on a later period.',
      evaluation: 'Ranking metrics (recall/NDCG@k) overall and per segment (cold-start vs warm), coverage, and online A/B tests.',
      trainSpeed: 3, predictSpeed: 3, interpretability: 3,
      library: 'Custom (numpy/pandas) + LightGBM LGBMRanker for learned combination',
    },
  },

  's6-rank': {
    summary: 'Learning to rank: models that order items for a query or user so the most relevant appear first.',
    simple: 'All three approaches train on (query, item, relevance) data and output a score used to sort items. Pointwise treats each item independently (plain regression/classification) — simplest baseline. Pairwise learns which of two items should be higher — better ordering. Listwise (LambdaMART) directly optimises list metrics like NDCG and is the usual production choice with gradient boosting.',
    related: ['learning-to-rank', 'pointwise-ranking', 'pairwise-ranking', 'lambdamart', 'ranking-metrics'],
    next: ['learning-to-rank'],
  },

  'learning-to-rank': {
    summary: 'Supervised learning of a scoring function whose ordering of items per query maximises ranking metrics such as NDCG.',
    simple: 'In search and recommendations, what matters is the order of results, not exact scores. Learning to rank (LTR) trains a model on examples grouped by query (or user session), each item labelled with how relevant it was (e.g. 0 = ignored, 1 = clicked, 2 = bought). The model learns to score items so that, within each query, more relevant ones come first.',
    why: 'A classifier trained on "clicked or not" optimises accuracy across all rows, but users only see the top few results of each query. LTR optimises exactly what matters: the order inside each query, emphasising the top positions.',
    how: [
      'Collect data grouped by query: (query_id, item features, query–item features, relevance label). Labels come from human judgements or logged behaviour (click < add-to-cart < purchase).',
      'Engineer features: text match scores (BM25), item popularity, price, user–item affinity, recommender scores.',
      'Split by query (GroupKFold / time) so the same query never appears in both train and test.',
      'Choose an approach: pointwise (regress relevance), pairwise (learn which of two items is better), listwise (optimise NDCG directly, e.g. LambdaMART).',
      'Train with group/qid information so the model knows which rows belong to the same list.',
      'Evaluate offline with NDCG@k, MAP@k, MRR — averaged over queries.',
      'Beware position bias in click labels (top results get clicked more just for being on top); use randomisation or click models where possible. Confirm with online A/B tests.',
    ],
    whenToUse: ['Search result ordering', 'Re-ranking recommendation candidates', 'Any problem where only the order within a group matters (ads, feeds, job matching)'],
    whenToAvoid: ['You need calibrated probabilities or absolute values', 'No grouping structure (a single global ranking — use a scored classifier)', 'Too few labelled queries'],
    pros: ['Optimises what users experience', 'Combines many signals in one model', 'Mature tooling (LightGBM, XGBoost)'],
    cons: ['Needs grouped, graded labels', 'Click labels are biased', 'Offline–online metric gaps'],
    math: {
      formulas: [
        { label: 'DCG@k', tex: String.raw`\text{DCG@}k=\sum_{i=1}^{k}\frac{2^{rel_i}-1}{\log_2(i+1)}` },
        { label: 'NDCG@k', tex: String.raw`\text{NDCG@}k=\frac{\text{DCG@}k}{\text{IDCG@}k}\in[0,1]` },
        { label: 'Mean Reciprocal Rank', tex: String.raw`\text{MRR}=\frac{1}{|Q|}\sum_{q\in Q}\frac{1}{\text{rank of first relevant item in }q}` },
      ],
      symbols: [['rel_i', 'graded relevance of the item at position i'], ['IDCG@k', 'DCG of the perfect ordering'], ['Q', 'set of queries']],
      notes: 'The log discount means mistakes at position 1 cost much more than mistakes at position 10.',
    },
    example: 'An online pharmacy re-ranks search results for queries like "paracetamol 650". Each query has 30 candidate products labelled 0 (no click), 1 (click), 2 (add to cart), 3 (purchase) from 3 months of logs. A LambdaMART model using text match, price, discount, brand affinity and stock features lifts NDCG@10 from 0.61 (text match only) to 0.74.',
    code: String.raw`import numpy as np
from lightgbm import LGBMRanker
from sklearn.metrics import ndcg_score

rng = np.random.RandomState(42)
n_q, per_q = 300, 20
X = rng.normal(size=(n_q * per_q, 5))                     # e.g. text match, price, rating, ...
true = 1.5 * X[:, 0] + X[:, 1] - 0.5 * X[:, 2] + rng.normal(0, 0.5, len(X))
y = np.digitize(true, np.quantile(true, [0.5, 0.8, 0.95]))   # graded relevance 0..3
qid = np.repeat(np.arange(n_q), per_q)
train, test = qid < 240, qid >= 240                      # split BY QUERY

ranker = LGBMRanker(objective="lambdarank", n_estimators=200, learning_rate=0.05, verbose=-1, random_state=42, n_jobs=1)
ranker.fit(X[train], y[train], group=[per_q] * 240)

def mean_ndcg(scores, k=10):
    return np.mean([ndcg_score([y[test][q * per_q:(q + 1) * per_q]], [scores[q * per_q:(q + 1) * per_q]], k=k)
                    for q in range(60)])

print(f"NDCG@10 text-match feature only: {mean_ndcg(X[test][:, 0]):.3f}")
print(f"NDCG@10 random order:            {mean_ndcg(rng.rand(test.sum())):.3f}")
print(f"NDCG@10 LambdaMART:              {mean_ndcg(ranker.predict(X[test])):.3f}")`,
    output: 'Compares mean NDCG@10 over 60 test queries: random ordering lowest, a single text-match feature better, LambdaMART highest.',
    pitfalls: ['Random row-level splits that put the same query in train and test.', 'Forgetting the group sizes (or giving them in the wrong order relative to rows).', 'Averaging NDCG over all rows instead of per query.', 'Treating clicks as unbiased relevance.'],
    related: ['pointwise-ranking', 'pairwise-ranking', 'lambdamart', 'ranking-metrics', 'recommendation-systems', 'group-kfold'],
    next: ['pointwise-ranking', 'ranking-metrics'],
    nextText: 'Start with a pointwise baseline, then move to pairwise/listwise models and compare NDCG@k per query.',
  },

  'pointwise-ranking': {
    summary: 'Treats ranking as ordinary regression or classification on each item\'s relevance, then sorts items by predicted score.',
    simple: 'The pointwise approach ignores that items come in lists. It simply trains a regressor (predict relevance 0–3) or classifier (predict probability of click) on every query–item row, and at serving time sorts each query\'s items by the predicted value. It is the easiest baseline and often decent.',
    why: 'You can reuse any standard model and existing skills. It is a quick first step before more specialised pairwise/listwise objectives, and it gives calibrated probabilities (e.g. click-through rate) that are useful in their own right, e.g. for ad pricing.',
    how: [
      'Prepare rows of (query, item) features and a relevance label.',
      'Train a regressor (relevance as a number) or classifier (relevant vs not; or multi-class grades).',
      'Predict a score for each candidate item of a new query.',
      'Sort the items in each query by score.',
      'Evaluate with NDCG@k / MAP@k per query (not RMSE or accuracy).',
    ],
    whenToUse: ['Quick baseline for any ranking task', 'You also need calibrated probabilities (CTR prediction)', 'Labels are absolute (e.g. graded by humans on a fixed scale)'],
    whenToAvoid: ['Relevance is only meaningful relative to other items in the same query', 'Top-position accuracy is critical (listwise is better)', 'Queries differ greatly in number of relevant items'],
    pros: ['Uses any regressor/classifier', 'Simple to train and explain', 'Gives probabilities/scores usable beyond ranking'],
    cons: ['Optimises the wrong objective (per-row error, not order)', 'Ignores query grouping — queries with many items dominate', 'Errors in low positions count as much as top positions'],
    math: {
      formulas: [
        { label: 'Pointwise regression loss', tex: String.raw`L=\sum_{q}\sum_{i\in q}\big(f(x_{qi})-rel_{qi}\big)^2` },
        { label: 'Pointwise classification loss', tex: String.raw`L=-\sum_{q,i}\big[y_{qi}\log\sigma(f(x_{qi}))+(1-y_{qi})\log(1-\sigma(f(x_{qi})))\big]` },
      ],
      symbols: [['f(x)', 'model score'], ['rel_{qi}', 'relevance of item i for query q'], [String.raw`\sigma`, 'sigmoid function']],
    },
    example: 'A classifieds site predicts the probability that a buyer contacts the seller for each listing shown in a search (CTR model with logistic regression → gradient boosting). Sorting by predicted contact probability raises NDCG@10 from 0.52 (newest first) to 0.63 — a strong baseline before trying LambdaMART.',
    code: String.raw`import numpy as np
from lightgbm import LGBMRegressor, LGBMRanker
from sklearn.metrics import ndcg_score

rng = np.random.RandomState(42)
n_q, per_q = 300, 15
X = rng.normal(size=(n_q * per_q, 6))
q_offset = np.repeat(rng.normal(0, 2, n_q), per_q)         # some queries have generally higher scores
true = X[:, 0] + 0.8 * X[:, 1] * X[:, 2] + q_offset
y = np.zeros(len(X), dtype=int)
for q in range(n_q):                                        # relevance is RELATIVE within a query
    s = slice(q * per_q, (q + 1) * per_q)
    y[s] = np.digitize(true[s], np.quantile(true[s], [0.6, 0.85, 0.95]))
qid = np.repeat(np.arange(n_q), per_q)
tr, te = qid < 240, qid >= 240

point = LGBMRegressor(n_estimators=200, learning_rate=0.05, verbose=-1, random_state=42, n_jobs=1).fit(X[tr], y[tr])
listw = LGBMRanker(n_estimators=200, learning_rate=0.05, verbose=-1, random_state=42, n_jobs=1).fit(X[tr], y[tr], group=[per_q] * 240)

def mean_ndcg(scores, k=5):
    yt = y[te]
    return np.mean([ndcg_score([yt[i:i + per_q]], [scores[i:i + per_q]], k=k) for i in range(0, len(yt), per_q)])

print(f"Pointwise (regression) NDCG@5: {mean_ndcg(point.predict(X[te])):.3f}")
print(f"Listwise (LambdaMART)  NDCG@5: {mean_ndcg(listw.predict(X[te])):.3f}")`,
    output: 'Both models rank well above chance; the pointwise regressor scores a decent NDCG@5 and the listwise LambdaMART model typically scores equal or higher.',
    pitfalls: ['Evaluating with RMSE/accuracy rather than per-query NDCG.', 'Ignoring query-level effects (popular queries dominate the loss).', 'Splitting rows randomly instead of by query.'],
    related: ['learning-to-rank', 'pairwise-ranking', 'lambdamart', 'logistic-regression', 'gradient-boosting'],
    next: ['pairwise-ranking', 'lambdamart'],
    nextText: 'If ordering within queries matters most, move to pairwise or listwise objectives.',
    mathConcepts: ['loss-functions', 'empirical-risk-minimization'],
    algo: {
      tasks: ['ranking'],
      family: 'other',
      principle: 'Predict each item\'s relevance independently with a regressor/classifier and sort by the prediction.',
      dataTypes: 'Query–item feature rows: numerical, encoded categorical, text-match scores',
      dataRequirements: 'Hundreds of queries with labelled items; more for complex models',
      scaling: 'recommended',
      scalingNote: 'Depends on the underlying model: needed for linear/logistic models, not for tree-based models.',
      assumptions: ['Relevance labels are comparable across queries'],
      hyperparams: [
        ['base model', 'Linear, tree ensemble, etc. — same tuning trade-offs as in regression/classification.'],
        ['label definition', 'Mapping of behaviour (click/cart/purchase) to relevance grades.'],
      ],
      complexity: 'Same as the underlying model',
      overfitting: 'Same as the underlying model; also overfits frequent queries.',
      evaluation: 'NDCG@k, MAP@k, MRR averaged per query on query-grouped hold-out; calibration if probabilities are used.',
      trainSpeed: 4, predictSpeed: 5, interpretability: 4,
      library: 'Any regressor/classifier, e.g. lightgbm.LGBMRegressor, sklearn LogisticRegression',
    },
  },

  'pairwise-ranking': {
    summary: 'Learns from pairs of items within a query which one should rank higher (RankNet, RankSVM, XGBoost rank:pairwise).',
    simple: 'Instead of predicting absolute relevance, pairwise methods look at two items for the same query and learn "A should be above B". RankSVM turns each pair into a classification example on the feature difference; RankNet uses a logistic loss on the score difference. Sorting by the learned score then gives the ranking.',
    why: 'Relevance is often relative: "better than the other results for this query" matters more than an absolute grade, and click data naturally gives preferences ("clicked result 3, skipped 1 and 2"). Pairwise losses learn ordering directly and ignore per-query offsets.',
    how: [
      'For each query, form pairs (i, j) where rel_i > rel_j.',
      'Model a score f(x). For RankNet, P(i ≻ j) = σ(f(x_i) − f(x_j)); loss = −log P(i ≻ j).',
      'For RankSVM with a linear f(x) = w·x: train a linear SVM / logistic regression on difference vectors x_i − x_j with label +1 (and the reverse pair with −1).',
      'Optimise with gradient descent (RankNet, gradient boosting with pairwise objective) or SVM solvers.',
      'Score new items with f(x) and sort within each query.',
      'Evaluate with NDCG@k / MAP / pairwise accuracy per query.',
    ],
    whenToUse: ['Preference data (A preferred to B) from clicks or comparisons', 'Queries have different relevance scales', 'Better ordering than pointwise with modest effort'],
    whenToAvoid: ['Very long lists (number of pairs grows ~ n²)', 'You need top-heavy optimisation (listwise LambdaMART is better)', 'Need calibrated probabilities'],
    pros: ['Learns relative order directly', 'Robust to per-query score offsets', 'Linear RankSVM is interpretable'],
    cons: ['O(n²) pairs per query', 'All pair errors weighted equally — a swap at positions 50/51 costs as much as at 1/2', 'Does not directly optimise NDCG'],
    math: {
      formulas: [
        { label: 'RankNet probability', tex: String.raw`P_{ij}=\sigma\big(f(x_i)-f(x_j)\big)=\frac{1}{1+e^{-(s_i-s_j)}}` },
        { label: 'Pairwise logistic loss', tex: String.raw`L=\sum_{q}\sum_{(i,j):\,rel_i>rel_j}\log\big(1+e^{-(s_i-s_j)}\big)` },
        { label: 'RankSVM', tex: String.raw`\min_w\ \tfrac12\lVert w\rVert^2+C\sum_{(i,j)}\max\big(0,\ 1-w^\top(x_i-x_j)\big)` },
      ],
      symbols: [['s_i = f(x_i)', 'model score of item i'], [String.raw`\sigma`, 'sigmoid'], ['C', 'SVM regularisation trade-off']],
    },
    example: 'A travel site logs that users clicked the 4th hotel while skipping the first three — giving 3 preference pairs per search. Training a pairwise model on 2 lakh such searches with features like price, rating, distance and discount improves NDCG@10 by 6 % over a pointwise CTR model.',
    code: String.raw`import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ndcg_score
from xgboost import XGBRanker

rng = np.random.RandomState(42)
n_q, per_q = 200, 12
X = rng.normal(size=(n_q * per_q, 4))                     # price, rating, distance, discount (scaled)
w_true = np.array([-1.0, 1.5, -0.7, 0.5])
qid = np.repeat(np.arange(n_q), per_q)
scores = X @ w_true + np.repeat(rng.normal(0, 3, n_q), per_q) + rng.normal(0, 0.3, len(X))
y = np.concatenate([np.argsort(np.argsort(scores[qid == q])) // 4 for q in range(n_q)])   # grades 0..2 within query
tr, te = qid < 160, qid >= 160

# --- RankSVM-style: classify pairwise differences ---
diffs, labels = [], []
for q in range(160):
    idx = np.flatnonzero(qid == q)
    for a in idx:
        for b in idx:
            if y[a] > y[b]:
                diffs += [X[a] - X[b], X[b] - X[a]]; labels += [1, 0]
pair_clf = LogisticRegression(fit_intercept=False).fit(np.array(diffs), labels)
print("Pairs used:", len(labels), " learned weights:", pair_clf.coef_.round(2).ravel())

# --- Gradient boosting with a pairwise objective ---
xgb = XGBRanker(objective="rank:pairwise", n_estimators=150, learning_rate=0.1, random_state=42, n_jobs=1)
xgb.fit(X[tr], y[tr], qid=qid[tr])

def mean_ndcg(s, k=5):
    return np.mean([ndcg_score([y[qid == q]], [s[qid[te] == q]], k=k) for q in range(160, n_q)])

print(f"NDCG@5 pairwise logistic (RankSVM-style): {mean_ndcg(X[te] @ pair_clf.coef_.ravel()):.3f}")
print(f"NDCG@5 XGBRanker rank:pairwise:          {mean_ndcg(xgb.predict(X[te])):.3f}")`,
    output: 'Prints the number of training pairs, learned weights close to the true direction (negative for price/distance, positive for rating/discount), and high NDCG@5 for both pairwise models.',
    pitfalls: ['Building pairs across different queries (meaningless).', 'Pair explosion on long lists — sample pairs.', 'Unsorted rows when passing qid/group to XGBoost/LightGBM.'],
    related: ['learning-to-rank', 'pointwise-ranking', 'lambdamart', 'linear-svm', 'logistic-regression', 'xgboost'],
    next: ['lambdamart'],
    nextText: 'Move to LambdaMART to weight swaps by their effect on NDCG at the top of the list.',
    mathConcepts: ['loss-functions', 'gradient-descent', 'dot-product', 'l2-regularization'],
    algo: {
      tasks: ['ranking'],
      family: 'other',
      principle: 'Learn a scoring function so that, for each pair in a query, the more relevant item gets the higher score (logistic or hinge loss on score differences).',
      dataTypes: 'Query–item feature rows with graded relevance or pairwise preferences',
      dataRequirements: 'Hundreds of queries; pairs grow quadratically with list length',
      scaling: 'recommended',
      scalingNote: 'Required for linear RankSVM/RankNet (penalty and gradient steps depend on feature scale); not needed for tree-based pairwise boosting.',
      assumptions: ['Preferences within a query are consistent with a single scoring function'],
      hyperparams: [
        ['C / regularisation', 'Linear models: too low → underfit; too high → overfit noisy preferences.'],
        ['pair sampling', 'Number of pairs per query; more = better signal but slower.'],
        ['n_estimators / learning_rate / max_depth', 'For boosted pairwise rankers — usual boosting trade-offs.'],
      ],
      complexity: 'O(Σ_q n_q²) pairs; linear model O(pairs·p) per epoch',
      overfitting: 'Moderate; noisy click-derived pairs can be fit too closely — regularise and validate per query.',
      evaluation: 'NDCG@k, MAP, pairwise accuracy averaged per query on query-grouped hold-out data.',
      trainSpeed: 3, predictSpeed: 5, interpretability: 3,
      library: 'xgboost.XGBRanker(objective="rank:pairwise"); sklearn LogisticRegression/LinearSVC on pair differences',
    },
  },

  lambdamart: {
    summary: 'Gradient-boosted trees trained with LambdaRank gradients that weight each pair swap by its change in NDCG — the standard listwise ranker.',
    simple: 'LambdaMART combines boosted decision trees (MART) with "lambda" gradients. Like pairwise methods it looks at pairs, but each pair\'s push is scaled by how much NDCG would change if the two items swapped places. Mistakes near the top of the list therefore matter much more than mistakes at the bottom, matching what users actually see.',
    why: 'NDCG is not differentiable (it depends on sorting), so it cannot be optimised directly with gradients. LambdaRank defines gradients that behave as if they were NDCG\'s, and boosting trees on them gives a fast, accurate, feature-friendly ranker — the workhorse of web search and e-commerce ranking.',
    how: [
      'Group training rows by query and provide graded relevance labels.',
      'Start with all scores s_i = 0.',
      'For each query, for each pair (i, j) with rel_i > rel_j, compute the RankNet gradient −σ(−(s_i − s_j)) and multiply it by |ΔNDCG_ij|, the change in NDCG from swapping i and j in the current ranking.',
      'Sum these "lambdas" per item: λ_i = Σ_j λ_ij (pushes up items that should be higher, especially near the top).',
      'Fit a regression tree to the lambdas (with Newton-step leaf values), add it to the ensemble with a learning rate, update scores.',
      'Repeat for n_estimators rounds; use early stopping on validation NDCG@k.',
      'At serving time, score candidates and sort within each query.',
    ],
    whenToUse: ['Production search and recommendation re-ranking', 'Many heterogeneous tabular features', 'Top-k quality (NDCG@k) is the target metric'],
    whenToAvoid: ['Very little labelled data (pointwise/heuristic baseline)', 'Need calibrated probabilities', 'Real-time latency budgets too tight for hundreds of trees on many candidates'],
    pros: ['Directly targets NDCG@k / top positions', 'Handles mixed, unscaled features and missing values', 'Fast with LightGBM/XGBoost', 'State of the art for tabular LTR'],
    cons: ['Needs grouped, graded labels', 'Many hyperparameters', 'Scores are not calibrated — only the order is meaningful', 'Less interpretable than linear rankers (use SHAP)'],
    math: {
      formulas: [
        { label: 'Lambda for a pair', tex: String.raw`\lambda_{ij}=\frac{-\sigma}{1+e^{\sigma(s_i-s_j)}}\;\big|\Delta\text{NDCG}_{ij}\big|` },
        { label: 'Lambda per item', tex: String.raw`\lambda_i=\sum_{j:\,rel_i>rel_j}\lambda_{ij}-\sum_{j:\,rel_j>rel_i}\lambda_{ji}` },
        { label: 'Target metric', tex: String.raw`\text{NDCG@}k=\frac{1}{\text{IDCG@}k}\sum_{r=1}^{k}\frac{2^{rel_{(r)}}-1}{\log_2(r+1)}` },
      ],
      symbols: [['s_i', 'current model score of item i'], [String.raw`|\Delta\text{NDCG}_{ij}|`, 'change in NDCG if i and j swap positions'], [String.raw`\sigma`, 'shape parameter of the sigmoid'], ['rel_{(r)}', 'relevance of the item at rank r']],
      notes: 'Pairs whose swap does not change NDCG@k (both outside the top-k) get zero weight — the model focuses on the head of the list.',
    },
    example: 'A grocery delivery app re-ranks 200 candidate products for each search query ("atta 10kg", "amul butter"). LightGBM LambdaMART with 45 features (text match, price per kg, past purchase by user, delivery-slot stock, margin) trained on 6 lakh queries improves NDCG@10 from 0.68 (pointwise CTR model) to 0.73 and search conversion by 4 % in an A/B test.',
    code: String.raw`import numpy as np
import pandas as pd
from lightgbm import LGBMRanker, early_stopping
from sklearn.metrics import ndcg_score

rng = np.random.RandomState(42)
n_q, per_q = 400, 25
df = pd.DataFrame({
    "qid": np.repeat(np.arange(n_q), per_q),
    "text_match": rng.rand(n_q * per_q),
    "price_per_kg": rng.lognormal(4, 0.4, n_q * per_q),       # Rs per kg, unscaled is fine for trees
    "bought_before": rng.binomial(1, 0.1, n_q * per_q),
    "rating": rng.uniform(3, 5, n_q * per_q),
})
util = 3 * df.text_match + 2 * df.bought_before + 0.8 * df.rating - 0.01 * df.price_per_kg + rng.normal(0, 0.4, len(df))
df["rel"] = util.groupby(df.qid).transform(lambda s: np.digitize(s, s.quantile([0.7, 0.9, 0.97]))).astype(int)

feats = ["text_match", "price_per_kg", "bought_before", "rating"]
tr, va, te = df[df.qid < 280], df[(df.qid >= 280) & (df.qid < 340)], df[df.qid >= 340]   # split by query
grp = lambda d: d.groupby("qid").size().to_numpy()                                       # rows must be sorted by qid

ranker = LGBMRanker(objective="lambdarank", n_estimators=500, learning_rate=0.05, num_leaves=31,
                    min_child_samples=20, verbose=-1, random_state=42, n_jobs=1)
ranker.fit(tr[feats], tr.rel, group=grp(tr), eval_set=[(va[feats], va.rel)], eval_group=[grp(va)],
           eval_at=[10], callbacks=[early_stopping(30, verbose=False)])
print("Best iteration:", ranker.best_iteration_)

te = te.assign(score=ranker.predict(te[feats]))
ndcg = te.groupby("qid").apply(lambda g: ndcg_score([g.rel], [g.score], k=10)).mean()
base = te.groupby("qid").apply(lambda g: ndcg_score([g.rel], [g.text_match], k=10)).mean()
print(f"Test NDCG@10  text-match only: {base:.3f}   LambdaMART: {ndcg:.3f}")
print("Feature importance (gain):", dict(zip(feats, ranker.booster_.feature_importance("gain").round(0).tolist())))`,
    output: 'Prints the early-stopped best iteration, test NDCG@10 for the text-match-only baseline vs LambdaMART (clearly higher), and gain-based feature importances led by text_match and bought_before.',
    pitfalls: [
      'Passing `group` sizes that do not match the row order (rows must be contiguous per query).',
      'Using raw relevance values above ~30 with the default label_gain (LightGBM needs a matching label_gain list).',
      'Evaluating with global AUC instead of per-query NDCG@k.',
      'Early-stopping on the test set.',
      'Treating output scores as probabilities.',
    ],
    related: ['learning-to-rank', 'pairwise-ranking', 'pointwise-ranking', 'lightgbm', 'xgboost', 'gradient-boosting', 'ranking-metrics'],
    next: ['ranking-metrics', 'hyperparameter-tuning'],
    nextText: 'Tune num_leaves, learning rate and n_estimators against validation NDCG@k, then confirm gains online with an A/B test.',
    advanced: 'LightGBM options: `lambdarank_truncation_level` limits pairs to the top positions; `label_gain` sets the gain per grade (default 2^rel − 1); `lambdarank_norm` normalises lambdas per query. XGBoost offers `rank:ndcg` and `rank:map` with `lambdarank_pair_method` ("topk" or "mean"). Position-debiasing (unbiased LambdaMART) is available in XGBoost ≥ 2.0 via `lambdarank_unbiased=True`.',
    mathConcepts: ['gradients', 'loss-functions', 'gradient-based-optimization', 'derivatives'],
    algo: {
      tasks: ['ranking'],
      family: 'ensemble',
      principle: 'Boost regression trees on LambdaRank gradients: pairwise logistic gradients scaled by the NDCG change of swapping each pair.',
      dataTypes: 'Query–item tabular features (numerical, categorical, missing values allowed) with graded relevance',
      dataRequirements: 'Hundreds to millions of queries; ideally 10+ candidates per query',
      scaling: 'not-needed',
      scalingNote: 'Tree splits depend only on the order of feature values, so scaling has no effect.',
      assumptions: ['Relevance labels reflect user utility', 'Training queries represent production queries'],
      hyperparams: [
        ['n_estimators + learning_rate', 'Too few/low → underfit; too many with high rate → overfit; use early stopping on NDCG@k.'],
        ['num_leaves / max_depth', 'Tree complexity. Too high → overfits frequent queries; too low → misses feature interactions.'],
        ['min_child_samples', 'Minimum rows per leaf; larger = smoother, less overfitting.'],
        ['eval_at / lambdarank_truncation_level', 'Which top-k positions to focus on.'],
        ['label_gain', 'Gain assigned to each relevance grade.'],
      ],
      complexity: 'Training O(n_estimators·(n·p + Σ_q n_q²)) roughly; prediction O(n_estimators·depth) per item',
      overfitting: 'Moderate to high with deep trees and many rounds; control with early stopping, min_child_samples and subsampling.',
      evaluation: 'NDCG@k (primary), MAP@k, MRR averaged per query on query- or time-grouped hold-out; online A/B test on conversion/CTR.',
      trainSpeed: 4, predictSpeed: 4, interpretability: 2,
      library: 'lightgbm.LGBMRanker(objective="lambdarank"); xgboost.XGBRanker(objective="rank:ndcg")',
    },
  },
};
