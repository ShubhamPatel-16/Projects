import pandas as pd
import time
import matplotlib.pyplot as plt
import networkx as nx
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import fpgrowth, association_rules
from pyvis.network import Network

# WEEK 1: Data Loading and Cleaning
df = pd.read_csv('transactions.csv')

print("Raw Data Shape:", df.shape)

# Basic Cleaning (assuming columns: TransactionID, Item, Quantity)
if 'Quantity' in df.columns:
    df = df[df['Quantity'] > 0]
df = df.dropna(subset=['TransactionID', 'Item'])

# Transform to Basket format
baskets = df.groupby('TransactionID')['Item'].apply(list).tolist()

# One-Hot Encoding
te = TransactionEncoder()
te_ary = te.fit(baskets).transform(baskets)
one_hot_df = pd.DataFrame(te_ary, columns=te.columns_)

# Exploratory Data Analysis.
print(f"Total Transactions: {df['TransactionID'].nunique()}")
print(f"Unique Products: {df['Item'].nunique()}")

# Top 10 Best-Selling Items
top10 = df['Item'].value_counts().head(10)
plt.figure(figsize=(10,6))
top10.plot(kind='bar', color='skyblue')
plt.title('Top 10 Best-Selling Items')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('top_items.png', dpi=300)
plt.close()

# WEEK 2: FP-Growth Algorithm
start_time = time.time()
frequent_itemsets = fpgrowth(one_hot_df, min_support=0.03, use_colnames=True)
print(f"FP-Growth completed in {time.time() - start_time:.2f} seconds")
print(f"Number of frequent itemsets: {len(frequent_itemsets)}")

# WEEK 3: Association Rules
rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.5)
rules = rules[rules['lift'] > 1.2]
rules = rules.sort_values(by='lift', ascending=False)
rules.to_csv('association_rules.csv', index=False)

print("\nTop 10 Strongest Rules (sorted by Lift):")
print(rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']].head(10))

# WEEK 4: Network Visualization
G = nx.Graph()
for idx, row in rules.iterrows():
    for antecedent in row['antecedents']:
        for consequent in row['consequents']:
            G.add_edge(antecedent, consequent, weight=round(row['lift'], 2))

# Static Plot
plt.figure(figsize=(14, 10))
pos = nx.spring_layout(G, seed=42)
nx.draw(G, pos, with_labels=True, node_color='lightgreen', node_size=2500,
        font_size=11, font_weight='bold', edge_color='darkblue',
        width=[data['weight'] * 1.8 for u, v, data in G.edges(data=True)])
plt.title('Product Association Network\n(Node Size = Popularity | Edge Thickness = Lift)', fontsize=16)
plt.savefig('product_network.png', dpi=300, bbox_inches='tight')
plt.close()

net = Network(height='800px', width='100%', bgcolor='#ffffff', font_color='black')
net.from_nx(G)
net.save_graph('product_network.html')

print("\nProject complete! Generated files: association_rules.csv, top_items.png, product_network.png, product_network.html")