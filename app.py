import os
import csv
import json
from openpyxl import load_workbook
from flask import Flask, render_template, request, redirect, url_for, flash
from werkzeug.utils import secure_filename
from models import db, Dataset, DataPoint, ClusteringResult
from clustering_logic import preprocess_data_pure, PureHAC, PureKMedoids, silhouette_score_pure, generate_svg_dendrogram, davies_bouldin_index, calinski_harabasz_index, cluster_summary

app = Flask(__name__)
app.config['SECRET_KEY'] = 'dev-key-secret-123'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///dinda_clustering.db'
app.config['UPLOAD_FOLDER'] = 'uploads'

db.init_app(app)

if not os.path.exists(app.config['UPLOAD_FOLDER']):
    os.makedirs(app.config['UPLOAD_FOLDER'])

def read_csv_file(filepath):
    rows = []
    with open(filepath, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows

def read_excel_file(filepath):
    wb = load_workbook(filepath, read_only=True, data_only=True)
    ws = wb.active
    rows = []
    header = []
    for i, row in enumerate(ws.iter_rows(values_only=True)):
        if i == 0:
            header = [str(h).strip() if h is not None else "" for h in row]
            continue
        values = row
        d = {}
        for j, h in enumerate(header):
            d[h] = values[j]
        rows.append(d)
    wb.close()
    return rows
def map_required_columns(rows):
    if not rows:
        return rows, []
    header = list(rows[0].keys())
    lower_map = {h.lower(): h for h in header}
    jenis_keys = ['jenis pestisida', 'jenis produk', 'produk', 'product', 'product type']
    kemasan_keys = ['packaging', 'kemasan', 'variasi kemasan', 'pack']
    volume_keys = ['volume (l/kg)', 'volume', 'pembelian', 'qty', 'jumlah', 'volume pembelian']
    def find_key(cands):
        for c in cands:
            if c in lower_map:
                return lower_map[c]
        # fallback by contains
        for h in header:
            hl = h.lower()
            for c in cands:
                if c in hl:
                    return h
        return None
    k_jenis = find_key(jenis_keys)
    k_kemasan = find_key(kemasan_keys)
    k_volume = find_key(volume_keys)
    selected_headers = []
    if k_jenis: selected_headers.append(k_jenis)
    if k_kemasan: selected_headers.append(k_kemasan)
    if k_volume: selected_headers.append(k_volume)
    filtered = []
    for r in rows:
        new_r = {}
        if k_jenis: new_r['Jenis Pestisida'] = r.get(k_jenis)
        if k_kemasan: new_r['Packaging'] = r.get(k_kemasan)
        if k_volume: new_r['Volume (L/KG)'] = r.get(k_volume)
        filtered.append(new_r)
    return filtered, ['Jenis Pestisida', 'Packaging', 'Volume (L/KG)']

@app.route('/')
def index():
    datasets = Dataset.query.order_by(Dataset.upload_date.desc()).all()
    results = ClusteringResult.query.order_by(ClusteringResult.timestamp.desc()).all()
    return render_template('index.html', datasets=datasets, results=results)

@app.route('/upload', methods=['GET', 'POST'])
def upload():
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No file part')
            return redirect(request.url)
        file = request.files['file']
        if file.filename == '':
            flash('No selected file')
            return redirect(request.url)
        
        if file and (file.filename.endswith('.csv') or file.filename.endswith('.xlsx')):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            new_dataset = Dataset(filename=filename)
            db.session.add(new_dataset)
            db.session.commit()
            
            flash('Dataset uploaded successfully!')
            return redirect(url_for('training', dataset_id=new_dataset.id))
        else:
            flash('Please upload a CSV or XLSX file.')
            
    return render_template('upload.html')

@app.route('/training/<int:dataset_id>', methods=['GET', 'POST'])
def training(dataset_id):
    dataset = Dataset.query.get_or_404(dataset_id)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], dataset.filename)
    
    ext = os.path.splitext(dataset.filename)[1].lower()
    if ext == '.xlsx':
        rows = read_excel_file(filepath)
    else:
        rows = read_csv_file(filepath)
    rows, required_headers = map_required_columns(rows)
    preview_rows = rows
    if rows:
        headers = required_headers if required_headers else list(rows[0].keys())
    else:
        headers = []
        
    preview_html = '<table class="table table-striped"><thead><tr>'
    for h in headers: preview_html += f'<th>{h}</th>'
    preview_html += '</tr></thead><tbody>'
    for r in preview_rows:
        preview_html += '<tr>'
        for h in headers:
            val = r.get(h, "")
            preview_html += f'<td>{"" if val is None else str(val)}</td>'
        preview_html += '</tr>'
    preview_html += '</tbody></table>'

    if request.method == 'POST':
        # 1. Preprocessing
        # Use required columns only
        numeric_cols = ['Volume (L/KG)'] if 'Volume (L/KG)' in headers else []
        categorical_cols = []
        if 'Jenis Pestisida' in headers: categorical_cols.append('Jenis Pestisida')
        if 'Packaging' in headers: categorical_cols.append('Packaging')

        X, feature_names = preprocess_data_pure(rows, numeric_cols, categorical_cols)
        
        # Limit data size for pure python speed (max 200 for demo safety)
        if len(X) > 300:
            X = X[:300]
            rows = rows[:300]
            flash('Data truncated to 300 rows for performance.')

        # Advanced options
        mode = request.form.get('mode', 'quick')
        k_override = request.form.get('k_override')
        try:
            k_override = int(k_override) if k_override else None
        except:
            k_override = None

        # 2. HAC
        import random as _rand
        _rand.seed(42)
        # Sample subset for HAC to speed up
        hac_sample_size = min(200, len(X))
        indices = list(range(len(X)))
        _rand.shuffle(indices)
        sample_idx = sorted(indices[:hac_sample_size])
        X_hac = [X[i] for i in sample_idx]
        rows_hac = [rows[i] for i in sample_idx]
        hac = PureHAC()
        history = hac.fit(X_hac)
        
        # Determine K (Largest jump in distance)
        # history[-1] is the last merge (2 -> 1).
        # We look at dist.
        last_dists = [step['dist'] for step in history[-10:]]
        # Calculate jumps
        max_jump = -1
        best_idx = -1
        for i in range(len(last_dists)-1):
            jump = last_dists[i+1] - last_dists[i]
            if jump > max_jump:
                max_jump = jump
                best_idx = i
        
        # if best_idx is 0 (first of last 10), it means jump happened early.
        # history length is N-1.
        # last merge is at index N-2. K=1.
        # history has merge steps.
        # To get K, we cut.
        # If we cut after step i, we have N - (i+1) clusters?
        # Let's use silhouette scan like before, easier.
        
        best_score = -1
        best_k = 2
        scan_max = request.form.get('scan_max')
        try:
            scan_max = int(scan_max) if scan_max else 6
        except:
            scan_max = 6
        if k_override and 2 <= k_override <= max(2, len(X_hac)-1):
            best_k = k_override
            labels = hac.get_labels(best_k)
            best_score = silhouette_score_pure(X_hac, labels)
        else:
            for k in range(2, min(scan_max, len(X_hac))):
                labels = hac.get_labels(k)
                s = silhouette_score_pure(X_hac, labels)
                if s > best_score:
                    best_score = s
                    best_k = k
                
        hac_labels = hac.get_labels(best_k)
        hac_svg = generate_svg_dendrogram(history, len(X_hac))
        
        # 3. K-Medoids
        kmed = PureKMedoids(k=best_k, max_iter=50 if len(X) > 500 else 100)
        kmed_labels = kmed.fit(X)
        kmed_score = silhouette_score_pure(X, kmed_labels)
        
        # Prepare Analysis Data for frontend
        # Count per cluster
        hac_counts = {}
        for l in hac_labels: hac_counts[l] = hac_counts.get(l, 0) + 1
        
        kmed_counts = {}
        for l in kmed_labels: kmed_counts[l] = kmed_counts.get(l, 0) + 1
        
        # Save Result
        # We store the chart data in analysis_text as JSON for now
        chart_data = {
            'hac_counts': hac_counts,
            'kmed_counts': kmed_counts,
            'kmed_labels': kmed_labels, # For potential scatter plot (passed but hard to render 2D without PCA in pure python)
            'mode': mode,
            'metrics': {
                'dbi_hac': davies_bouldin_index(X_hac, hac_labels),
                'ch_hac': calinski_harabasz_index(X_hac, hac_labels),
                'dbi_kmed': davies_bouldin_index(X, kmed_labels),
                'ch_kmed': calinski_harabasz_index(X, kmed_labels)
            },
            'sample_indices': sample_idx
        }
        
        result = ClusteringResult(
            dataset_id=dataset.id,
            hac_k=best_k,
            hac_silhouette=best_score,
            hac_img_dendrogram=f"data:image/svg+xml;base64,{hac_svg}",
            kmedoids_k=best_k,
            kmedoids_silhouette=kmed_score,
            kmedoids_img_clusters="", # We will render chartjs on frontend
            analysis_text=json.dumps(chart_data)
        )
        db.session.add(result)
        db.session.commit()
        
        return redirect(url_for('results', result_id=result.id))

    return render_template('training.html', dataset=dataset, preview=preview_html)

@app.route('/results/<int:result_id>')
def results(result_id):
    result = ClusteringResult.query.get_or_404(result_id)
    dataset = Dataset.query.get(result.dataset_id)
    
    chart_data = json.loads(result.analysis_text)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], dataset.filename)
    ext = os.path.splitext(dataset.filename)[1].lower()
    if ext == '.xlsx':
        rows = read_excel_file(filepath)
    else:
        rows = read_csv_file(filepath)
    rows, required_headers = map_required_columns(rows)
    # Use stored kmed labels to avoid recomputation (faster)
    kmed_labels = chart_data.get('kmed_labels', [])
    # If labels length mismatches rows (unlikely), truncate safely
    if len(kmed_labels) != len(rows):
        kmed_labels = kmed_labels[:len(rows)]
    summary_kmed = cluster_summary(rows, kmed_labels)
    # HAC summary uses counts from sample to keep results responsive
    summary_hac = {}
    for k, v in chart_data.get('hac_counts', {}).items():
        summary_hac[int(k)] = {'count': v, 'mean_volume': 0.0, 'top_jenis': [], 'top_pack': []}
    return render_template('results.html', result=result, dataset=dataset, chart_data=chart_data, summary_hac=summary_hac, summary_kmed=summary_kmed)

@app.route('/results/<int:result_id>/summary.csv')
def download_summary(result_id):
    result = ClusteringResult.query.get_or_404(result_id)
    dataset = Dataset.query.get(result.dataset_id)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], dataset.filename)
    ext = os.path.splitext(dataset.filename)[1].lower()
    if ext == '.xlsx':
        rows = read_excel_file(filepath)
    else:
        rows = read_csv_file(filepath)
    rows, required_headers = map_required_columns(rows)
    numeric_cols = ['Volume (L/KG)'] if 'Volume (L/KG)' in required_headers else []
    categorical_cols = []
    if 'Jenis Pestisida' in required_headers: categorical_cols.append('Jenis Pestisida')
    if 'Packaging' in required_headers: categorical_cols.append('Packaging')
    X, _ = preprocess_data_pure(rows, numeric_cols, categorical_cols)
    hac = PureHAC()
    hac.fit(X)
    hac_labels = hac.get_labels(result.hac_k)
    kmed = PureKMedoids(k=result.kmedoids_k)
    kmed_labels = kmed.fit(X)
    summary_hac = cluster_summary(rows, hac_labels)
    summary_kmed = cluster_summary(rows, kmed_labels)
    import io
    import csv as _csv
    buffer = io.StringIO()
    writer = _csv.writer(buffer)
    writer.writerow(['Method','Cluster','Count','MeanVolume','TopJenis','TopPackaging'])
    for mname, summ in [('HAC', summary_hac), ('KMedoids', summary_kmed)]:
        for cid, info in summ.items():
            tj = "; ".join([f"{a}({b})" for a,b in info['top_jenis']])
            tp = "; ".join([f"{a}({b})" for a,b in info['top_pack']])
            writer.writerow([mname, cid, info['count'], f"{info['mean_volume']:.3f}", tj, tp])
    buffer.seek(0)
    from flask import Response
    return Response(buffer.getvalue(), mimetype='text/csv', headers={"Content-Disposition": f"attachment;filename=summary_{result_id}.csv"})

if __name__ == '__main__':
    with app.app_context():
        db.create_all()
    app.run(debug=True, port=5000)
