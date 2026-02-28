"""
deep_feature_extraction.py
Using deep learning (autoencoder) for credit card data feature extraction and dimensionality reduction
Fixed errors when CUST_ID column is included
"""

import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')

# Deep learning related libraries
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# Visualization related libraries
import matplotlib.pyplot as plt
import seaborn as sns

def setup_gpu():
    """Setup GPU (if available)"""
    # Set GPU memory growth
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print(f"GPU available: {gpus}")
            return True
        except RuntimeError as e:
            print(f"GPU setup error: {e}")
    print("Using CPU for training")
    return False

def load_and_prepare_data():
    """Load standardized data and preprocess"""
    # Get current file directory
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Try to load standardized data
    normalized_data_path = os.path.join(current_dir, '..', 'data', 'data1.csv')
    original_data_path = os.path.join(current_dir, '..', 'data', 'rawdata.csv')
    
    if os.path.exists(normalized_data_path):
        print("Loading standardized data (data1.csv)...")
        df = pd.read_csv(normalized_data_path)
    elif os.path.exists(original_data_path):
        print("Loading original data (rawdata.csv)...")
        df = pd.read_csv(original_data_path)
        # Handle missing values
        df = df.fillna(df.median(numeric_only=True))
    else:
        raise FileNotFoundError("Data file not found, please ensure data1.csv or rawdata.csv exists")
    
    print(f"Data shape: {df.shape}")
    print(f"Feature list: {list(df.columns)}")
    
    return df

def preprocess_for_autoencoder(df):
    """Prepare data for autoencoder"""
    # Check if CUST_ID column exists
    has_cust_id = 'CUST_ID' in df.columns
    
    # Separate ID and features
    if has_cust_id:
        customer_ids = df['CUST_ID']
        X = df.drop('CUST_ID', axis=1)
        print(f"CUST_ID column separated, remaining features: {X.shape[1]}")
    else:
        customer_ids = None
        X = df.copy()
        print(f"CUST_ID column not found, using all {df.shape[1]} features")
    
    # Handle other possible non-numeric columns
    non_numeric_cols = X.select_dtypes(exclude=[np.number]).columns
    if len(non_numeric_cols) > 0:
        print(f"Non-numeric columns found: {list(non_numeric_cols)}")
        # Can choose to delete or encode, temporarily delete
        X = X.drop(non_numeric_cols, axis=1)
        print(f"Features after removing non-numeric columns: {X.shape[1]}")
    
    # Standardize data
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    print(f"Processed features count: {X_scaled.shape[1]}")
    
    # Split training and validation sets
    X_train, X_val = train_test_split(X_scaled, test_size=0.2, random_state=42)
    
    return X_train, X_val, customer_ids, scaler, X.columns

def build_autoencoder(input_dim, latent_dim=4):
    """Build autoencoder model"""
    print(f"\nBuilding autoencoder...")
    print(f"Input dimension: {input_dim}")
    print(f"Latent space dimension: {latent_dim}")
    
    # Encoder
    encoder_input = keras.Input(shape=(input_dim,), name='encoder_input')
    
    # Encoder hidden layers - gradually reducing dimension
    encoded = layers.Dense(64, activation='relu', name='encoder_dense_1')(encoder_input)
    encoded = layers.BatchNormalization(name='encoder_bn_1')(encoded)
    encoded = layers.Dense(32, activation='relu', name='encoder_dense_2')(encoded)
    encoded = layers.BatchNormalization(name='encoder_bn_2')(encoded)
    encoded = layers.Dense(16, activation='relu', name='encoder_dense_3')(encoded)
    encoded = layers.BatchNormalization(name='encoder_bn_3')(encoded)
    
    # Latent space (bottleneck layer) - this is our desired 4 features
    latent_space = layers.Dense(latent_dim, activation='tanh', name='latent_space')(encoded)
    
    # Decoder - symmetric to encoder
    decoded = layers.Dense(16, activation='relu', name='decoder_dense_1')(latent_space)
    decoded = layers.BatchNormalization(name='decoder_bn_1')(decoded)
    decoded = layers.Dense(32, activation='relu', name='decoder_dense_2')(decoded)
    decoded = layers.BatchNormalization(name='decoder_bn_2')(decoded)
    decoded = layers.Dense(64, activation='relu', name='decoder_dense_3')(decoded)
    decoded = layers.BatchNormalization(name='decoder_bn_3')(decoded)
    
    # Output layer - reconstruct input
    decoder_output = layers.Dense(input_dim, activation='linear', name='decoder_output')(decoded)
    
    # Create autoencoder model
    autoencoder = models.Model(encoder_input, decoder_output, name='autoencoder')
    
    # Create separate encoder model
    encoder = models.Model(encoder_input, latent_space, name='encoder')
    
    # Create separate decoder model
    latent_input = keras.Input(shape=(latent_dim,), name='latent_input')
    
    # Reconstruct decoder path
    decoder_layers = autoencoder.layers[-7:]  # Get decoder-related layers
    decoder_output_reconstructed = latent_input
    for layer in decoder_layers:
        decoder_output_reconstructed = layer(decoder_output_reconstructed)
    
    decoder = models.Model(latent_input, decoder_output_reconstructed, name='decoder')
    
    # Compile model
    autoencoder.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='mse',
        metrics=['mae']
    )
    
    # Print model architecture
    print("\nAutoencoder architecture:")
    autoencoder.summary()
    
    return autoencoder, encoder, decoder

def train_autoencoder(autoencoder, X_train, X_val):
    """Train autoencoder"""
    print("\nStarting autoencoder training...")
    
    # Setup callbacks
    callbacks_list = [
        callbacks.EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True,
            verbose=1
        ),
        callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1
        ),
        callbacks.ModelCheckpoint(
            filepath='best_autoencoder.h5',
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        )
    ]
    
    # Train model
    history = autoencoder.fit(
        X_train, X_train,
        epochs=100,
        batch_size=32,
        validation_data=(X_val, X_val),
        callbacks=callbacks_list,
        verbose=1
    )
    
    return history

def plot_training_history(history):
    """Plot training history"""
    plt.figure(figsize=(12, 4))
    
    # Plot loss
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (MSE)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot MAE
    plt.subplot(1, 2, 2)
    plt.plot(history.history['mae'], label='Training MAE')
    plt.plot(history.history['val_mae'], label='Validation MAE')
    plt.title('Model MAE')
    plt.xlabel('Epoch')
    plt.ylabel('MAE')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save image
    current_dir = os.path.dirname(os.path.abspath(__file__))
    save_path = os.path.join(current_dir, '..', 'data', 'training_history.png')
    plt.savefig(save_path, dpi=100, bbox_inches='tight')
    plt.show()
    
    print(f"Training history plot saved to: {save_path}")

def extract_and_analyze_features(encoder, X_scaled, customer_ids, original_columns):
    """Extract features and analyze"""
    print("\nExtracting latent features...")
    
    # Use encoder to extract features
    latent_features = encoder.predict(X_scaled, verbose=0)
    
    # Create feature names
    feature_names = [f'Deep_Feature_{i+1}' for i in range(latent_features.shape[1])]
    
    # Create dataframe with extracted features
    latent_df = pd.DataFrame(latent_features, columns=feature_names)
    
    # Add customer ID (if available)
    if customer_ids is not None:
        latent_df.insert(0, 'CUST_ID', customer_ids.values)
    
    # Analyze extracted features (excluding CUST_ID column)
    print("\nExtracted features statistics:")
    numeric_features_df = latent_df.drop('CUST_ID', axis=1) if 'CUST_ID' in latent_df.columns else latent_df
    print(numeric_features_df.describe())
    
    # Analyze feature correlations (only for numerical features)
    print("\nCorrelations between extracted features:")
    corr_matrix = numeric_features_df.corr()
    print(corr_matrix)
    
    # Plot correlation heatmap
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, fmt='.2f')
    plt.title('Extracted Features Correlation Matrix')
    
    # Save image
    current_dir = os.path.dirname(os.path.abspath(__file__))
    save_path = os.path.join(current_dir, '..', 'data', 'latent_features_correlation.png')
    plt.savefig(save_path, dpi=100, bbox_inches='tight')
    plt.show()
    
    # Plot feature distributions
    plt.figure(figsize=(12, 8))
    for i, feature in enumerate(feature_names):
        plt.subplot(2, 2, i+1)
        plt.hist(latent_df[feature], bins=30, edgecolor='black', alpha=0.7)
        plt.title(f'{feature} Distribution')
        plt.xlabel('Value')
        plt.ylabel('Frequency')
        plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_path = os.path.join(current_dir, '..', 'data', 'latent_features_distribution.png')
    plt.savefig(save_path, dpi=100, bbox_inches='tight')
    plt.show()
    
    return latent_df, feature_names

def interpret_latent_features(encoder, X_scaled, original_columns, feature_names):
    """Interpret relationship between latent features and original features"""
    print("\nAnalyzing business meaning of latent features...")
    
    # Calculate contribution of original features to latent features
    # Understand by looking at encoder first layer weights
    encoder_weights = encoder.layers[1].get_weights()[0]  # First Dense layer weights
    
    # Find most important original features for each latent feature
    for i in range(len(feature_names)):
        print(f"\nImportant original features for {feature_names[i]}:")
        
        # Get absolute weights
        weights = np.abs(encoder_weights[:, i])
        
        # Find top 5 original features with highest weights
        top_indices = np.argsort(weights)[-5:][::-1]
        
        for idx in top_indices:
            if idx < len(original_columns):
                feature_name = original_columns[idx]
                weight = encoder_weights[idx, i]
                print(f"  {feature_name}: {weight:.4f}")

def save_extracted_features(latent_df):
    """Save extracted features"""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    save_path = os.path.join(current_dir, '..', 'data', 'data2.csv')
    
    # Save to CSV
    latent_df.to_csv(save_path, index=False)
    print(f"\nExtracted features saved to: {save_path}")
    print(f"Saved data shape: {latent_df.shape}")
    
    # Also save in other formats for later use
    save_path_npy = os.path.join(current_dir, '..', 'data', 'latent_features.npy')
    # Save numerical features part (excluding CUST_ID)
    if 'CUST_ID' in latent_df.columns:
        np.save(save_path_npy, latent_df.drop('CUST_ID', axis=1).values)
    else:
        np.save(save_path_npy, latent_df.values)
    print(f"Numerical feature array saved to: {save_path_npy}")
    
    return save_path

def main():
    """Main function"""
    print("="*60)
    print("Deep Learning Feature Extraction Program")
    print("Using autoencoder to extract 4 core features from credit card data")
    print("="*60)
    
    try:
        # Setup GPU (if available)
        setup_gpu()
        
        # 1. Load data
        df = load_and_prepare_data()
        
        # 2. Preprocess data
        X_train, X_val, customer_ids, scaler, original_columns = preprocess_for_autoencoder(df)
        
        # 3. Build autoencoder
        input_dim = X_train.shape[1]
        autoencoder, encoder, decoder = build_autoencoder(input_dim, latent_dim=4)
        
        # 4. Train autoencoder
        history = train_autoencoder(autoencoder, X_train, X_val)
        
        # 5. Plot training history
        plot_training_history(history)
        
        # 6. Prepare full dataset for feature extraction
        print("\nPreparing full dataset for feature extraction...")
        
        # Separate CUST_ID column (if exists)
        if customer_ids is not None:
            X_full = df.drop('CUST_ID', axis=1)
        else:
            X_full = df.copy()
        
        # Remove other non-numeric columns
        non_numeric_cols = X_full.select_dtypes(exclude=[np.number]).columns
        if len(non_numeric_cols) > 0:
            X_full = X_full.drop(non_numeric_cols, axis=1)
        
        # Standardize full dataset
        X_full_scaled = scaler.transform(X_full)
        
        # 7. Extract features
        latent_df, feature_names = extract_and_analyze_features(
            encoder, X_full_scaled, customer_ids, original_columns
        )
        
        # 8. Interpret feature meanings
        interpret_latent_features(encoder, X_full_scaled, original_columns, feature_names)
        
        # 9. Save extracted features
        save_path = save_extracted_features(latent_df)
        
        # 10. Show extracted features preview
        print("\n" + "="*60)
        print("Extracted features preview (first 10 rows):")
        print(latent_df.head(10))
        
        print("\n" + "="*60)
        print("Feature extraction completed!")
        print(f"Successfully extracted 4 core features from {input_dim} original features")
        print(f"Extracted features saved to: {save_path}")
        print(f"Data format: CUST_ID + 4 Deep_Feature columns")
        
    except FileNotFoundError as e:
        print(f"File error: {e}")
        print("Please ensure data files are in correct location")
    except Exception as e:
        print(f"Error during processing: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()