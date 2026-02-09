from flask_sqlalchemy import SQLAlchemy
from datetime import datetime

db = SQLAlchemy()

class Dataset(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    filename = db.Column(db.String(100), nullable=False)
    upload_date = db.Column(db.DateTime, default=datetime.utcnow)
    data_points = db.relationship('DataPoint', backref='dataset', cascade='all, delete-orphan')

class DataPoint(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    dataset_id = db.Column(db.Integer, db.ForeignKey('dataset.id'), nullable=False)
    product_type = db.Column(db.String(50))
    packaging = db.Column(db.String(50))
    volume = db.Column(db.Float)

class ClusteringResult(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    dataset_id = db.Column(db.Integer, db.ForeignKey('dataset.id'), nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
    
    # HAC Results
    hac_k = db.Column(db.Integer)
    hac_silhouette = db.Column(db.Float)
    hac_img_dendrogram = db.Column(db.Text) # Base64 string
    
    # K-Medoids Results
    kmedoids_k = db.Column(db.Integer)
    kmedoids_silhouette = db.Column(db.Float)
    kmedoids_img_clusters = db.Column(db.Text) # Base64 string
    
    # Comparison Analysis
    analysis_text = db.Column(db.Text)

