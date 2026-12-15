import Foundation
import ImageIO
import Vision

private func printError(_ message: String) {
    if let data = "\(message)\n".data(using: .utf8) {
        FileHandle.standardError.write(data)
    }
}

private func usage() {
    let text = """
    Usage: vision-ocr [--fast] <image-path>

    Runs on-device macOS Apple Vision OCR (VNRecognizeTextRequest) and writes
    recognized text to stdout.

    Options:
      --fast      Use .fast recognition level instead of .accurate
      -h, --help  Show this help message
    """
    print(text)
}

private func loadCGImage(from path: String) -> CGImage? {
    let url = URL(fileURLWithPath: path) as CFURL
    guard let source = CGImageSourceCreateWithURL(url, nil) else {
        return nil
    }
    return CGImageSourceCreateImageAtIndex(source, 0, nil)
}

private func runOCR(imagePath: String, fastMode: Bool) -> Int32 {
    guard FileManager.default.fileExists(atPath: imagePath) else {
        printError("vision-ocr: file not found: \(imagePath)")
        return 1
    }

    guard let cgImage = loadCGImage(from: imagePath) else {
        printError("vision-ocr: failed to decode image: \(imagePath)")
        return 1
    }

    let request = VNRecognizeTextRequest()
    request.recognitionLevel = fastMode ? .fast : .accurate
    request.usesLanguageCorrection = true
    if #available(macOS 13.0, *) {
        request.automaticallyDetectsLanguage = true
    }

    let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
    do {
        try handler.perform([request])
    } catch {
        printError("vision-ocr: Vision request failed: \(error.localizedDescription)")
        return 1
    }

    guard let observations = request.results, !observations.isEmpty else {
        return 0
    }

    // Sort observations into natural reading order (top-to-bottom, left-to-right).
    let sorted = observations.sorted { lhs, rhs in
        let yDiff = abs(lhs.boundingBox.midY - rhs.boundingBox.midY)
        if yDiff > 0.015 {
            return lhs.boundingBox.midY > rhs.boundingBox.midY
        }
        return lhs.boundingBox.minX < rhs.boundingBox.minX
    }

    var lines: [String] = []
    lines.reserveCapacity(sorted.count)
    for observation in sorted {
        if let candidate = observation.topCandidates(1).first {
            let trimmed = candidate.string.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty {
                lines.append(trimmed)
            }
        }
    }

    if !lines.isEmpty {
        print(lines.joined(separator: "\n"))
    }
    return 0
}

let args = Array(CommandLine.arguments.dropFirst())
if args.isEmpty || args.contains("-h") || args.contains("--help") {
    usage()
    exit(args.isEmpty ? 2 : 0)
}

var fastMode = false
var imagePath: String?

for arg in args {
    if arg == "--fast" {
        fastMode = true
    } else if arg.hasPrefix("-") {
        printError("vision-ocr: unknown option: \(arg)")
        exit(2)
    } else if imagePath == nil {
        imagePath = arg
    } else {
        printError("vision-ocr: unexpected argument: \(arg)")
        exit(2)
    }
}

guard let targetPath = imagePath else {
    printError("vision-ocr: missing image path")
    exit(2)
}

exit(runOCR(imagePath: targetPath, fastMode: fastMode))
