import math
import random
import csv
import io
from typing import List, Dict

def calculate_distance(p1, p2):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(p1, p2)))

def mean(numbers):
    return sum(numbers) / len(numbers)

def std_dev(numbers):
    avg = mean(numbers)
    variance = sum((x - avg) ** 2 for x in numbers) / len(numbers)
    return math.sqrt(variance)

def preprocess_data_pure(rows, numeric_cols, categorical_cols):
    columns = {}
    for row in rows:
        for k, v in row.items():
            if k not in columns: columns[k] = []
            columns[k].append(v)
    processed_data = [[] for _ in rows]
    feature_names = []
    for col in categorical_cols:
        cleaned = [(("" if v is None else str(v))) for v in columns[col]]
        unique_vals = sorted(list(set(cleaned)), key=lambda x: str(x))
        for val in unique_vals:
            feature_names.append(f"{col}_{val}")
        for i, row in enumerate(rows):
            val = ("" if row.get(col) is None else str(row.get(col)))
            vec = [1 if val == u else 0 for u in unique_vals]
            processed_data[i].extend(vec)
    for col in numeric_cols:
        raw_vals = columns[col]
        nums = []
        for x in raw_vals:
            try:
                nums.append(float(x))
            except:
                nums.append(None)
        valid = [x for x in nums if x is not None]
        mu = mean(valid) if valid else 0.0
        sigma = std_dev(valid) if valid and std_dev(valid) != 0 else 1.0
        if sigma == 0: sigma = 1
        feature_names.append(col)
        for i, val in enumerate(nums):
            v = mu if val is None else val
            scaled = (v - mu) / sigma
            processed_data[i].append(scaled)
    return processed_data, feature_names

class PureHAC:
    def __init__(self, linkage='single'):
        self.linkage = linkage
        self.history = [] # Stores (cluster_a, cluster_b, distance, new_cluster_id)
        
    def fit(self, data):
        # data: list of lists (vectors)
        self.data = data
        n = len(data)
        
        # Initial clusters: each point is a cluster
        clusters = {i: [i] for i in range(n)} # id -> list of point indices
        active_clusters = list(range(n))
        next_cluster_id = n
        
        # Precompute distance matrix (upper triangle)
        # For single linkage, we need dist between clusters.
        # Init: dist between points
        dists = {}
        for i in range(n):
            for j in range(i+1, n):
                d = calculate_distance(data[i], data[j])
                dists[tuple(sorted((i, j)))] = d
        
        while len(active_clusters) > 1:
            # Find min distance pair
            min_dist = float('inf')
            pair = None
            
            # This is O(N^3) or O(N^2 log N) - slow for python but okay for small data (<200 points)
            # Optimizing: Track min dists?
            # For this demo, brute force over active pairs
            best_i, best_j = -1, -1
            
            for i in range(len(active_clusters)):
                cid1 = active_clusters[i]
                for j in range(i+1, len(active_clusters)):
                    cid2 = active_clusters[j]
                    
                    # Dist between cluster cid1 and cid2
                    # Single Linkage: Min dist between any point in cid1 and any point in cid2
                    # We can use the precomputed point distances
                    c_dist = float('inf')
                    for p1 in clusters[cid1]:
                        for p2 in clusters[cid2]:
                            key = tuple(sorted((p1, p2)))
                            if dists[key] < c_dist:
                                c_dist = dists[key]
                    
                    if c_dist < min_dist:
                        min_dist = c_dist
                        pair = (cid1, cid2)
                        
            # Merge
            c1, c2 = pair
            new_id = next_cluster_id
            next_cluster_id += 1
            
            clusters[new_id] = clusters[c1] + clusters[c2]
            del clusters[c1]
            del clusters[c2]
            
            active_clusters.remove(c1)
            active_clusters.remove(c2)
            active_clusters.append(new_id)
            
            self.history.append({
                'c1': c1, 'c2': c2, 'dist': min_dist, 'new_id': new_id, 
                'size': len(clusters[new_id])
            })
            
        return self.history

    def get_labels(self, k):
        # Reconstruct clusters for K
        # We perform n-k merges
        n = len(self.data)
        total_merges = n - k
        
        current_clusters = {i: [i] for i in range(n)}
        
        for i in range(total_merges):
            step = self.history[i]
            c1, c2, new_id = step['c1'], step['c2'], step['new_id']
            current_clusters[new_id] = current_clusters[c1] + current_clusters[c2]
            del current_clusters[c1]
            del current_clusters[c2]
            
        # Assign labels
        labels = [0] * n
        label_id = 0
        for cid, points in current_clusters.items():
            for p in points:
                labels[p] = label_id
            label_id += 1
        return labels

class PureKMedoids:
    def __init__(self, k, max_iter=100):
        self.k = k
        self.max_iter = max_iter
        
    def fit(self, data):
        random.seed(42)
        n = len(data)
        if self.k > n: self.k = n
        
        # Init
        medoid_indices = random.sample(range(n), self.k)
        labels = [-1] * n
        # Optional distance matrix for speed (for moderate n)
        use_matrix = n <= 500
        dist_matrix = None
        if use_matrix:
            dist_matrix = [[0.0]*n for _ in range(n)]
            for i in range(n):
                for j in range(i+1, n):
                    d = calculate_distance(data[i], data[j])
                    dist_matrix[i][j] = d
                    dist_matrix[j][i] = d
        
        for _ in range(self.max_iter):
            changes = 0
            # Assign
            new_labels = []
            for i in range(n):
                min_d = float('inf')
                best_m = -1
                for midx, m in enumerate(medoid_indices):
                    d = dist_matrix[i][m] if use_matrix else calculate_distance(data[i], data[m])
                    if d < min_d:
                        min_d = d
                        best_m = midx
                new_labels.append(best_m)
            
            if new_labels == labels:
                break
            labels = new_labels
            
            # Update Medoids
            for i in range(self.k):
                cluster_points = [idx for idx, lab in enumerate(labels) if lab == i]
                if not cluster_points: continue
                
                min_total_dist = float('inf')
                best_new_medoid = medoid_indices[i]
                
                for candidate in cluster_points:
                    total_dist = 0
                    for other in cluster_points:
                        total_dist += (dist_matrix[candidate][other] if use_matrix else calculate_distance(data[candidate], data[other]))
                    if total_dist < min_total_dist:
                        min_total_dist = total_dist
                        best_new_medoid = candidate
                
                medoid_indices[i] = best_new_medoid
                
        self.medoid_indices = medoid_indices
        self.labels = labels
        return labels

def silhouette_score_pure(data, labels):
    n = len(data)
    unique_labels = set(labels)
    if len(unique_labels) < 2 or len(unique_labels) == n:
        return 0.0
        
    s_values = []
    for i in range(n):
        own_cluster = labels[i]
        
        # a(i): mean dist to own cluster
        own_points = [data[j] for j in range(n) if labels[j] == own_cluster and j != i]
        if not own_points:
            s_values.append(0)
            continue
            
        a = sum(calculate_distance(data[i], p) for p in own_points) / len(own_points)
        
        # b(i): min mean dist to other clusters
        min_b = float('inf')
        for l in unique_labels:
            if l == own_cluster: continue
            other_points = [data[j] for j in range(n) if labels[j] == l]
            if not other_points: continue
            b = sum(calculate_distance(data[i], p) for p in other_points) / len(other_points)
            if b < min_b: min_b = b
            
        s = (min_b - a) / max(a, min_b)
        s_values.append(s)
        
    return sum(s_values) / len(s_values)

def _cluster_centroid(data, indices):
    dim = len(data[0])
    sums = [0.0]*dim
    for idx in indices:
        for d in range(dim):
            sums[d] += data[idx][d]
    n = len(indices) if indices else 1
    return [s/n for s in sums]

def davies_bouldin_index(data: List[List[float]], labels: List[int]) -> float:
    clusters = {}
    for i, l in enumerate(labels):
        clusters.setdefault(l, []).append(i)
    k = len(clusters)
    if k < 2: return 0.0
    centroids = {l: _cluster_centroid(data, idxs) for l, idxs in clusters.items()}
    S = {}
    for l, idxs in clusters.items():
        if not idxs:
            S[l] = 0.0
            continue
        dsum = 0.0
        for i in idxs:
            dsum += calculate_distance(data[i], centroids[l])
        S[l] = dsum/len(idxs)
    R_sum = 0.0
    for i in clusters.keys():
        max_ratio = 0.0
        for j in clusters.keys():
            if i == j: continue
            Mij = calculate_distance(centroids[i], centroids[j])
            if Mij == 0: continue
            ratio = (S[i] + S[j]) / Mij
            if ratio > max_ratio:
                max_ratio = ratio
        R_sum += max_ratio
    return R_sum / k

def calinski_harabasz_index(data: List[List[float]], labels: List[int]) -> float:
    n = len(data)
    clusters = {}
    for i, l in enumerate(labels):
        clusters.setdefault(l, []).append(i)
    k = len(clusters)
    if k < 2 or k >= n: return 0.0
    # overall centroid
    overall = _cluster_centroid(data, list(range(n)))
    # between and within dispersion
    B = 0.0
    W = 0.0
    for l, idxs in clusters.items():
        c = _cluster_centroid(data, idxs)
        # between: n_l * ||c - overall||^2
        dist2 = calculate_distance(c, overall)**2
        B += len(idxs) * dist2
        # within: sum ||x - c||^2
        for i in idxs:
            W += calculate_distance(data[i], c)**2
    return (B/(k-1)) / (W/(n-k)) if W > 0 else 0.0

def cluster_summary(rows: List[Dict], labels: List[int]):
    from collections import Counter
    out = {}
    for i, l in enumerate(labels):
        r = rows[i]
        out.setdefault(l, {'count': 0, 'volumes': [], 'jenis': [], 'pack': []})
        out[l]['count'] += 1
        v = r.get('Volume (L/KG)')
        try:
            out[l]['volumes'].append(float(v) if v is not None else 0.0)
        except:
            out[l]['volumes'].append(0.0)
        out[l]['jenis'].append("" if r.get('Jenis Pestisida') is None else str(r.get('Jenis Pestisida')))
        out[l]['pack'].append("" if r.get('Packaging') is None else str(r.get('Packaging')))
    result = {}
    for l, info in out.items():
        cnt = info['count']
        mean_vol = sum(info['volumes'])/cnt if cnt else 0.0
        jenis_top = Counter(info['jenis']).most_common(3)
        pack_top = Counter(info['pack']).most_common(3)
        result[l] = {
            'count': cnt,
            'mean_volume': mean_vol,
            'top_jenis': jenis_top,
            'top_pack': pack_top
        }
    return result

def generate_svg_dendrogram(history, n_samples):
    # Very basic dendrogram SVG generator
    # history: list of merges
    # We need to compute x, y coordinates
    
    # Map cluster_id -> (x, y)
    # Leaf nodes: y=0, x=distributed
    max_width = 1200
    step = max(2, int(max_width / max(1, n_samples)))
    width = min(n_samples * step + 20, max_width + 20)
    positions = {}
    for i in range(n_samples):
        positions[i] = {'x': i * step + 5, 'y': 0}
        
    svg_lines = []
    max_y = 0
    
    for step in history:
        c1, c2, dist, new_id = step['c1'], step['c2'], step['dist'], step['new_id']
        p1 = positions[c1]
        p2 = positions[c2]
        
        new_x = (p1['x'] + p2['x']) / 2
        new_y = dist * 10 # Scale up for visibility
        if new_y == 0: new_y = 0.5 # Minimum height
        if new_y <= max(p1['y'], p2['y']): new_y = max(p1['y'], p2['y']) + 5 # Ensure going up
        
        positions[new_id] = {'x': new_x, 'y': new_y}
        max_y = max(max_y, new_y)
        
        # Draw lines: (x1, y1) -> (x1, new_y) -> (x2, new_y) -> (x2, y2)
        svg_lines.append(f'<line x1="{p1["x"]}" y1="{300 - p1["y"]}" x2="{p1["x"]}" y2="{300 - new_y}" stroke="black" stroke-width="1"/>')
        svg_lines.append(f'<line x1="{p2["x"]}" y1="{300 - p2["y"]}" x2="{p2["x"]}" y2="{300 - new_y}" stroke="black" stroke-width="1"/>')
        svg_lines.append(f'<line x1="{p1["x"]}" y1="{300 - new_y}" x2="{p2["x"]}" y2="{300 - new_y}" stroke="black" stroke-width="1"/>')
        
    svg_content = f'<svg width="{width}" height="320" xmlns="http://www.w3.org/2000/svg">'
    svg_content += "".join(svg_lines)
    svg_content += '</svg>'
    
    return base64.b64encode(svg_content.encode('utf-8')).decode('utf-8')
    
import base64
