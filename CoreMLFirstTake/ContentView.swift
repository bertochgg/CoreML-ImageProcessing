//
//  ContentView.swift
//  CoreMLFirstTake
//
//  Created by HighWind on 20/06/26.
//

import CoreML
import Vision
import UIKit
import SwiftUI
import PhotosUI

struct Prediction: Identifiable {
    let id = UUID()
    let label: String
    let confidence: Double
}

@Observable
final class ImageClassifier {
    var predictions: [Prediction] = []
    var isProcessing = false
    var errorMessage: String?

    // 1. Load the Core ML model wrapped in a Vision container.
    private let visionModel: VNCoreMLModel?

    init() {
        do {
            let config = MLModelConfiguration()
            config.computeUnits = .all
            let coreMLModel = try MobileNetV2(configuration: config).model
            self.visionModel = try VNCoreMLModel(for: coreMLModel)
        } catch {
            self.visionModel = nil
            // Can't touch errorMessage here cleanly before full init,
            // so just print; the guard in classify() handles the nil case.
            print("Failed to load model: \(error.localizedDescription)")
        }
    }

    func classify(_ image: UIImage) {
        guard let visionModel else { return }
        guard let cgImage = image.cgImage else {
            errorMessage = "Could not read image data."
            return
        }

        isProcessing = true
        predictions = []

        // 2. Build the request. The completion handler runs when inference finishes.
        let request = VNCoreMLRequest(model: visionModel) { [weak self] request, error in
            self?.handleResults(request: request, error: error)
        }
        // Vision resizes the image to the model's expected input for us.
        request.imageCropAndScaleOption = .centerCrop

        // 3. Run it off the main thread.
        DispatchQueue.global(qos: .userInitiated).async {
            let handler = VNImageRequestHandler(cgImage: cgImage, orientation: .up)
            do {
                try handler.perform([request])
            } catch {
                DispatchQueue.main.async {
                    self.errorMessage = "Inference failed: \(error.localizedDescription)"
                    self.isProcessing = false
                }
            }
        }
    }

    // 4. Parse results back on the main thread (we're updating UI state).
    private func handleResults(request: VNRequest, error: Error?) {
        DispatchQueue.main.async {
            self.isProcessing = false

            if let error {
                self.errorMessage = error.localizedDescription
                return
            }

            guard let results = request.results as? [VNClassificationObservation] else {
                self.errorMessage = "Unexpected result type."
                return
            }

            // Top 3 predictions, sorted by confidence (already sorted by Vision).
            self.predictions = results.prefix(5).map {
                Prediction(label: $0.identifier, confidence: Double($0.confidence))
            }
        }
    }
}

struct ContentView: View {
    @State private var classifier = ImageClassifier()
    @State private var selectedItem: PhotosPickerItem?
    @State private var selectedImage: UIImage?

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 20) {
                    imagePreview
                    PhotosPicker(selection: $selectedItem, matching: .images) {
                        Label("Choose a Photo", systemImage: "photo.on.rectangle")
                            .frame(maxWidth: .infinity)
                            .padding()
                            .background(.blue, in: RoundedRectangle(cornerRadius: 12))
                            .foregroundStyle(.white)
                    }
                    resultsSection
                }
                .padding()
            }
            .navigationTitle("Core ML Classifier")
            .onChange(of: selectedItem) { _, newItem in
                Task { await loadImage(from: newItem) }
            }
        }
    }

    @ViewBuilder
    private var imagePreview: some View {
        if let selectedImage {
            Image(uiImage: selectedImage)
                .resizable()
                .scaledToFit()
                .frame(maxHeight: 300)
                .clipShape(RoundedRectangle(cornerRadius: 12))
        } else {
            RoundedRectangle(cornerRadius: 12)
                .fill(.gray.opacity(0.15))
                .frame(height: 300)
                .overlay(Text("No image selected").foregroundStyle(.secondary))
        }
    }

    @ViewBuilder
    private var resultsSection: some View {
        if classifier.isProcessing {
            ProgressView("Analyzing…")
        } else if let error = classifier.errorMessage {
            Text(error).foregroundStyle(.red)
        } else if !classifier.predictions.isEmpty {
            VStack(alignment: .leading, spacing: 12) {
                Text("Predictions").font(.headline)
                ForEach(classifier.predictions) { p in
                    HStack {
                        Text(p.label.capitalized)
                        Spacer()
                        Text("\(Int(p.confidence * 100))%")
                            .foregroundStyle(.secondary)
                            .monospacedDigit()
                    }
                    ProgressView(value: p.confidence)
                }
            }
            .padding()
            .background(.gray.opacity(0.1), in: RoundedRectangle(cornerRadius: 12))
        }
    }

    private func loadImage(from item: PhotosPickerItem?) async {
        guard let item,
              let data = try? await item.loadTransferable(type: Data.self),
              let uiImage = UIImage(data: data) else { return }
        selectedImage = uiImage
        classifier.classify(uiImage)
    }
}

#Preview {
    ContentView()
}
