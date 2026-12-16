import Foundation
import Vision
import ImageIO

guard CommandLine.arguments.count >= 2 else {
    print("""
    {"success":false,"error":"Image path is required"}
    """)
    exit(1)
}

let imagePath = CommandLine.arguments[1]
let imageURL = URL(fileURLWithPath: imagePath)

guard let imageSource = CGImageSourceCreateWithURL(
    imageURL as CFURL,
    nil
) else {
    print("""
    {"success":false,"error":"Could not open image"}
    """)
    exit(1)
}

guard let image = CGImageSourceCreateImageAtIndex(
    imageSource,
    0,
    nil
) else {
    print("""
    {"success":false,"error":"Could not decode image"}
    """)
    exit(1)
}

let request = VNRecognizeTextRequest { request, error in

    if let error = error {
        print("""
        {"success":false,"error":"\(error.localizedDescription)"}
        """)
        exit(1)
    }

    guard let observations =
        request.results as? [VNRecognizedTextObservation]
    else {
        print("""
        {"success":false,"error":"No text recognized"}
        """)
        exit(1)
    }

    // --------------------------------------------------------
    // OCR TEXT
    // --------------------------------------------------------

    // Sort from top to bottom of the receipt.
    let sortedObservations = observations.sorted {
        $0.boundingBox.minY > $1.boundingBox.minY
    }

    var lines: [[String: Any]] = []

    for observation in sortedObservations {

        guard let candidate =
            observation.topCandidates(1).first
        else {
            continue
        }

        lines.append([
            "text": candidate.string,
            "confidence": candidate.confidence
        ])
    }

    let fullText = lines
        .compactMap { $0["text"] as? String }
        .joined(separator: "\n")


    // --------------------------------------------------------
    // FIND THE ACTUAL PAYABLE TOTAL
    //
    // Supports:
    //   TOTAL: 52841.00
    //   TOTAL
    //   52841.00
    //   GRAND TOTAL: 52841.00
    //   AMOUNT DUE: 52841.00
    //
    // Rejects:
    //   TOTAL SAVING: 75.00
    //   TOTAL SAVINGS
    //   DISCOUNT
    //   YOU SAVED
    // --------------------------------------------------------

    var totalAmount: Double? = nil
    var totalConfidence: Float? = nil
    var totalLine: String? = nil


    let acceptedLabels = [
        "total",
        "tota1",
        "grand total",
        "net total",
        "net payable",
        "amount payable",
        "amount due",
        "total amount"
    ]


    // --------------------------------------------------------
    // PASS 1
    // Look for TOTAL and amount on the same line.
    // Example:
    // TOTAL: 1075.46
    // --------------------------------------------------------

    let sameLineRegex = try! NSRegularExpression(
        pattern: #"(?i)^\s*(?:grand\s+total|net\s+payable|amount\s+payable|amount\s+due|total\s+amount|net\s+total|total|tota1)\s*:?\s*([\d,]+(?:\.\d{1,2})?)\s*$"#,
        options: []
    )


    for index in 0..<lines.count {

        guard let rawText =
            lines[index]["text"] as? String
        else {
            continue
        }

        let text = rawText
            .trimmingCharacters(
                in: .whitespacesAndNewlines
            )

        let normalized = text
            .lowercased()
            .trimmingCharacters(
                in: .whitespacesAndNewlines
            )


        // NEVER accept saving/discount lines.
        if normalized.contains("saving")
            || normalized.contains("savings")
            || normalized.contains("discount")
            || normalized.contains("saved")
            || normalized.contains("you saved")
        {
            continue
        }


        let range = NSRange(
            location: 0,
            length: text.utf16.count
        )


        if let match = sameLineRegex.firstMatch(
            in: text,
            options: [],
            range: range
        ) {

            if let amountRange =
                Range(
                    match.range(at: 1),
                    in: text
                )
            {

                let rawAmount = String(
                    text[amountRange]
                )

                let cleanedAmount = rawAmount
                    .replacingOccurrences(
                        of: ",",
                        with: ""
                    )


                if let value =
                    Double(cleanedAmount)
                {

                    totalAmount = value
                    totalLine = text

                    totalConfidence =
                        (lines[index]["confidence"] as? Float)
                        ?? 0.0
                }
            }
        }
    }


    // --------------------------------------------------------
    // PASS 2
    // Handle:
    //
    // TOTAL
    // 1075.46
    //
    // --------------------------------------------------------

    for index in 0..<lines.count {

        guard let rawText =
            lines[index]["text"] as? String
        else {
            continue
        }

        let text = rawText
            .trimmingCharacters(
                in: .whitespacesAndNewlines
            )

        let normalized = text
            .lowercased()
            .trimmingCharacters(
                in: .whitespacesAndNewlines
            )


        // Skip invalid labels.
        if normalized.contains("saving")
            || normalized.contains("savings")
            || normalized.contains("discount")
            || normalized.contains("saved")
            || normalized.contains("you saved")
        {
            continue
        }


        guard acceptedLabels.contains(
            normalized
        ) else {
            continue
        }


        var nextIndex = index + 1


        while nextIndex < lines.count
              && nextIndex <= index + 3 {

            guard let nextRawText =
                lines[nextIndex]["text"] as? String
            else {
                nextIndex += 1
                continue
            }


            let nextText = nextRawText
                .trimmingCharacters(
                    in: .whitespacesAndNewlines
                )

            let nextNormalized =
                nextText.lowercased()


            // Don't cross into subtotal/discount sections.
            if nextNormalized.contains("saving")
                || nextNormalized.contains("savings")
                || nextNormalized.contains("discount")
                || nextNormalized.contains("saved")
                || nextNormalized.contains("subtotal")
            {
                break
            }


            let numberRegex =
                try! NSRegularExpression(
                    pattern: #"^\s*([\d,]+(?:\.\d{1,2})?)\s*$"#,
                    options: []
                )


            let nextRange = NSRange(
                location: 0,
                length: nextText.utf16.count
            )


            if let numberMatch =
                numberRegex.firstMatch(
                    in: nextText,
                    options: [],
                    range: nextRange
                )
            {

                if let amountRange =
                    Range(
                        numberMatch.range(at: 1),
                        in: nextText
                    )
                {

                    let rawAmount = String(
                        nextText[amountRange]
                    )

                    let cleanedAmount =
                        rawAmount.replacingOccurrences(
                            of: ",",
                            with: ""
                        )


                    if let value =
                        Double(cleanedAmount)
                    {

                        totalAmount = value

                        totalLine =
                            "\(text) \(nextText)"

                        totalConfidence =
                            (lines[index]["confidence"] as? Float)
                            ?? 0.0
                    }


                    break
                }
            }


            nextIndex += 1
        }
    }


    // --------------------------------------------------------
    // JSON OUTPUT
    // --------------------------------------------------------

    var output: [String: Any] = [
        "success": true,
        "text": fullText,
        "lines": lines
    ]


    if let totalAmount = totalAmount {
        output["total_amount"] = totalAmount
    }


    if let totalConfidence = totalConfidence {
        output["total_confidence"] = totalConfidence
    }


    if let totalLine = totalLine {
        output["total_line"] = totalLine
    }


    do {

        let data = try JSONSerialization.data(
            withJSONObject: output,
            options: []
        )

        print(
            String(
                data: data,
                encoding: .utf8
            )!
        )

    } catch {

        print("""
        {"success":false,"error":"Could not create JSON output"}
        """)
    }
}


// ============================================================
// VISION SETTINGS
// ============================================================

request.recognitionLevel = .accurate

request.recognitionLanguages = [
    "en-US"
]

request.usesLanguageCorrection = false


// ============================================================
// RUN OCR
// ============================================================

let handler = VNImageRequestHandler(
    cgImage: image,
    options: [:]
)

do {

    try handler.perform([
        request
    ])

} catch {

    print("""
    {"success":false,"error":"\(error.localizedDescription)"}
    """)
}