// CodeRunner's native helper for the file index (macOS): text in images with Vision, PDF pages with PDFKit
// (scanned pages, and pages mostly covered by pictures, read with Vision), and file events with FSEvents. Output
// is one JSON object per line.
//
//   files-helper ocr                     image paths on stdin, one per line -> {"path", "text"}
//   files-helper pdf <path> <max> <0|1>  -> {"pages": [...], "total": n}; 1 reads scanned pages with OCR
//   files-helper unlock <path> <out>     -> {"written": out, "total": n}: a copy without the password
//   files-helper watch <folder>...       -> {"paths": [...]} as files change; exits when stdin closes
//   files-helper keychain get <account>  -> {"password": p} or {"missing": true}
//   files-helper keychain set <account>  the password on stdin -> {"kept": true}
//   files-helper keychain delete <account> -> {"deleted": true | false}
//   files-helper keychain list           -> {"accounts": [...]}
//
// pdf and unlock read a locked PDF's password from stdin, never from the arguments, which any process can list.
// A locked PDF they cannot open answers {"error", "locked": "no password" | "wrong password"}. keychain keeps the
// passwords the owner asked to remember in the login Keychain, as generic passwords of one service: the account is
// the file's or folder's path, the password goes in on stdin and comes out on stdout.

import AppKit
import CoreServices
import Foundation
import ImageIO
import PDFKit
import Security
import Vision

func emit(_ object: [String: Any]) {
    guard let data = try? JSONSerialization.data(withJSONObject: object),
          let line = String(data: data, encoding: .utf8) else { return }
    FileHandle.standardOutput.write((line + "\n").data(using: .utf8)!)
}

// After the Mac's disk filled, the accurate model failed on every image ("nilError"; the system's model compiler
// had stopped working) until a restart, and every picture read as empty. The fast model still worked, so it
// reads the picture when the accurate one fails. Picture by picture: the accurate model also turns down the odd
// image on a healthy Mac, and one such picture must not send every later one to the fast model.
// `expectsText`: a scanned page, where finding nothing is more likely a failed run than a blank page (the accurate
// model can come back empty while the Neural Engine is busy), so an empty result goes to the fast model as well.

private func readText(_ image: CGImage, level: VNRequestTextRecognitionLevel) throws -> String {
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = level
    request.usesLanguageCorrection = true
    if #available(macOS 13.0, *) { request.automaticallyDetectsLanguage = true }
    try VNImageRequestHandler(cgImage: image, options: [:]).perform([request])
    return (request.results ?? []).compactMap { $0.topCandidates(1).first?.string }.joined(separator: "\n")
}

// Vision can block all recognition in this process while compiling its
// accurate model. Tell the parent to retry the read in a fresh fast helper.
// No files are written by either the OCR or PDF text operation.
private final class Recognition: @unchecked Sendable {
    let done = DispatchSemaphore(value: 0)
    // Written once by the worker. Only read after its own semaphore signals.
    var text: String?
}

func recognize(_ image: CGImage, expectsText: Bool = false) -> String {
    if !["ocr-fast", "pdf-fast"].contains(CommandLine.arguments[1]) {
        let result = Recognition()
        DispatchQueue.global(qos: .userInitiated).async {
            result.text = try? readText(image, level: .accurate)
            result.done.signal()
        }
        guard result.done.wait(timeout: .now() + 6) == .success else {
            emit(["retry_fast": true])
            exit(0)
        }
        if let text = result.text, !(expectsText && text.isEmpty) { return text }
    }
    return (try? readText(image, level: .fast)) ?? ""
}

func image(at path: String) -> CGImage? {
    guard let source = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil) else { return nil }
    // At most 2048 pixels: camera photos are read in a fraction of the time, and text stays legible.
    let options: [CFString: Any] = [kCGImageSourceCreateThumbnailFromImageAlways: true,
                                    kCGImageSourceThumbnailMaxPixelSize: 2048,
                                    kCGImageSourceCreateThumbnailWithTransform: true]
    guard let picture = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary) else { return nil }
    // Transparent pixels read as black, which hides dark text: put the picture on white first.
    guard picture.alphaInfo != .none, picture.alphaInfo != .noneSkipFirst, picture.alphaInfo != .noneSkipLast,
          let canvas = CGContext(data: nil, width: picture.width, height: picture.height, bitsPerComponent: 8,
                                 bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(),
                                 bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return picture }
    let area = CGRect(x: 0, y: 0, width: picture.width, height: picture.height)
    canvas.setFillColor(CGColor(gray: 1, alpha: 1))
    canvas.fill(area)
    canvas.draw(picture, in: area)
    return canvas.makeImage() ?? picture
}

func ocr() {
    while let line = readLine() {
        let path = line.trimmingCharacters(in: .whitespacesAndNewlines)
        if path.isEmpty { continue }
        autoreleasepool { emit(["path": path, "text": image(at: path).map { recognize($0) } ?? ""]) }
    }
}

// Short text may be a footer on a scan, or all the wording of a digital ticket.
let scannedText = 20
// A page whose pictures cover at least this share of it is read by OCR too, though its text layer is not empty: a
// scan with a printed footer or a stamp holds only those lines in its layer, while a text page with a logo stays
// near 0. Over 2,652 pages of real PDFs this read 153 pages, and on 24 of them OCR found at least twice the text.
let pictureCovered = 0.5

/// A PDF page drawn at 2,048 pixels on its longer side, for reading its words.
func render(_ page: PDFPage, longest: CGFloat = 2048) -> CGImage? {
    let bounds = page.bounds(for: .mediaBox)
    guard bounds.width.isFinite, bounds.height.isFinite, bounds.width > 0, bounds.height > 0 else { return nil }
    let scale = longest / max(bounds.width, bounds.height, 1)
    return page.thumbnail(of: CGSize(width: bounds.width * scale, height: bounds.height * scale), for: .mediaBox)
        .cgImage(forProposedRect: nil, context: nil, hints: nil)
}

/// Track drawing operations and the area covered by images on a PDF page.
final class Drawing {
    var placement = CGAffineTransform.identity
    var saved: [CGAffineTransform] = []
    var area = 0.0
    var artwork = false
}

/// For longer text layers, use the share of the page covered by pictures.
/// A scan covers nearly all the page while a logo usually covers very little.
func needsRecognition(_ page: CGPDFPage, short: Bool) -> Bool {
    let box = page.getBoxRect(.mediaBox)
    guard box.width > 0, box.height > 0, let table = CGPDFOperatorTableCreate() else { return short }
    // Keep the original glyphs of short text-only pages. Forms, inline images
    // and outlined lettering can carry more text than the PDF text layer.
    if short {
        for op in ["BI", "ID", "sh", "f", "F", "f*", "B", "B*", "b", "b*", "S", "s"] {
            CGPDFOperatorTableSetCallback(table, op) { _, info in
                Unmanaged<Drawing>.fromOpaque(info!).takeUnretainedValue().artwork = true
            }
        }
    }
    CGPDFOperatorTableSetCallback(table, "q") { _, info in
        let drawing = Unmanaged<Drawing>.fromOpaque(info!).takeUnretainedValue()
        drawing.saved.append(drawing.placement)
    }
    CGPDFOperatorTableSetCallback(table, "Q") { _, info in
        let drawing = Unmanaged<Drawing>.fromOpaque(info!).takeUnretainedValue()
        if let placement = drawing.saved.popLast() { drawing.placement = placement }
    }
    CGPDFOperatorTableSetCallback(table, "cm") { scanner, info in
        let drawing = Unmanaged<Drawing>.fromOpaque(info!).takeUnretainedValue()
        var values = [CGPDFReal](repeating: 0, count: 6)
        for index in (0..<6).reversed() { guard CGPDFScannerPopNumber(scanner, &values[index]) else { return } }
        drawing.placement = CGAffineTransform(a: values[0], b: values[1], c: values[2], d: values[3],
                                              tx: values[4], ty: values[5]).concatenating(drawing.placement)
    }
    CGPDFOperatorTableSetCallback(table, "Do") { scanner, info in
        let drawing = Unmanaged<Drawing>.fromOpaque(info!).takeUnretainedValue()
        drawing.artwork = true
        var name: UnsafePointer<CChar>?
        guard CGPDFScannerPopName(scanner, &name), let name,
              let object = CGPDFContentStreamGetResource(CGPDFScannerGetContentStream(scanner), "XObject", name)
        else { return }
        var stream: CGPDFStreamRef?
        var subtype: UnsafePointer<CChar>?
        guard CGPDFObjectGetValue(object, .stream, &stream), let stream,
              let dictionary = CGPDFStreamGetDictionary(stream),
              CGPDFDictionaryGetName(dictionary, "Subtype", &subtype), let subtype, String(cString: subtype) == "Image"
        else { return }
        // An image fills the unit square, placed on the page by the current transform.
        let placed = CGRect(x: 0, y: 0, width: 1, height: 1).applying(drawing.placement)
        drawing.area += Double(abs(placed.width * placed.height))
    }
    let drawing = Drawing()
    let content = CGPDFContentStreamCreateWithPage(page)
    let scanner = CGPDFScannerCreate(content, table, Unmanaged.passUnretained(drawing).toOpaque())
    guard CGPDFScannerScan(scanner) else { return short }
    return short ? drawing.artwork : drawing.area / Double(box.width * box.height) >= pictureCovered
}

/// The password the caller wrote on stdin, or "" (the indexer writes none: stdin is empty).
func givenPassword() -> String {
    var text = String(decoding: FileHandle.standardInput.readDataToEndOfFile(), as: UTF8.self)
    if text.hasSuffix("\n") { text.removeLast() }
    return text
}

/// The PDF, unlocked, or nil once the reason is emitted. Bank and tax statements are often locked with a
/// password: their pages render blank and read as nothing, which looked like an empty document. Without a
/// password the file stays findable by its name; a wrong one is told apart, so the owner is asked again rather
/// than told the file is unreadable.
func opened(_ path: String) -> PDFDocument? {
    guard let document = PDFDocument(url: URL(fileURLWithPath: path)) else {
        emit(["error": "cannot open the PDF (damaged or password protected)"])
        return nil
    }
    if document.isLocked && !document.unlock(withPassword: "") {
        let password = givenPassword()
        if password.isEmpty {
            emit(["error": "the PDF is password protected; only its name is searchable", "locked": "no password"])
            return nil
        }
        if !document.unlock(withPassword: password) {
            emit(["error": "the password given does not open the PDF", "locked": "wrong password"])
            return nil
        }
    }
    return document
}

/// A copy of a PDF that opens without its password, for code that has none. Written from the unlocked document,
/// PDFKit leaves the encryption out (qpdf --show-encryption: "File is not encrypted").
func unlock(_ path: String, to out: String) {
    guard let document = opened(path) else { return }
    if document.write(to: URL(fileURLWithPath: out)) {
        emit(["written": out, "total": document.pageCount])
    } else {
        emit(["error": "the unlocked copy could not be written"])
    }
}

func pdf(_ path: String, maxPages: Int, readScans: Bool) {
    guard let document = opened(path) else { return }
    var pages: [String] = []
    for index in 0..<min(document.pageCount, maxPages) {
        autoreleasepool {
            guard let page = document.page(at: index) else { pages.append(""); return }
            var text = page.string ?? ""
            let layer = text.trimmingCharacters(in: .whitespacesAndNewlines)
            let short = layer.count < scannedText
            if readScans, layer.isEmpty || (page.pageRef.map { needsRecognition($0, short: short) } ?? short),
               let scan = render(page) {
                let recognized = recognize(scan, expectsText: true)
                if recognized.count > layer.count { text = recognized }
            }
            pages.append(text)
        }
    }
    emit(["pages": pages, "total": document.pageCount])
}

func watch(_ folders: [String]) {
    let callback: FSEventStreamCallback = { _, _, count, paths, _, _ in
        let changed = (unsafeBitCast(paths, to: NSArray.self) as? [String]) ?? []
        emit(["paths": Array(changed.prefix(count))])
    }
    var context = FSEventStreamContext()
    let flags = kFSEventStreamCreateFlagFileEvents | kFSEventStreamCreateFlagUseCFTypes | kFSEventStreamCreateFlagNoDefer
    guard let stream = FSEventStreamCreate(nil, callback, &context, folders as CFArray,
                                           FSEventStreamEventId(kFSEventStreamEventIdSinceNow), 0.5,
                                           FSEventStreamCreateFlags(flags)) else { exit(1) }
    FSEventStreamSetDispatchQueue(stream, DispatchQueue.main)
    FSEventStreamStart(stream)
    // The parent holds stdin open; when it goes away, so does the watcher.
    DispatchQueue.global().async {
        while readLine() != nil {}
        exit(0)
    }
    dispatchMain()
}

let keychainService = "CodeRunner file password"

func keychainQuery(_ account: String?) -> [String: Any] {
    var query: [String: Any] = [kSecClass as String: kSecClassGenericPassword,
                                kSecAttrService as String: keychainService]
    if let account = account { query[kSecAttrAccount as String] = account }
    return query
}

func keychain(_ action: String, _ account: String?) {
    // Never a dialog: an item this build of the helper may not read without asking (a rebuilt helper is another
    // program to the Keychain) reads as an error, and the owner is asked for the password in the app instead.
    SecKeychainSetUserInteractionAllowed(false)
    switch (action, account) {
    case ("get", let account?):
        var query = keychainQuery(account)
        query[kSecReturnData as String] = true
        query[kSecMatchLimit as String] = kSecMatchLimitOne
        var found: CFTypeRef?
        let status = SecItemCopyMatching(query as CFDictionary, &found)
        if status == errSecSuccess, let data = found as? Data {
            emit(["password": String(decoding: data, as: UTF8.self)])
        } else if status == errSecItemNotFound {
            emit(["missing": true])
        } else {
            emit(["error": "the Keychain answered \(status)"])
        }
    case ("set", let account?):
        let data = FileHandle.standardInput.readDataToEndOfFile()
        guard !data.isEmpty else {
            emit(["error": "no password on stdin"])
            return
        }
        var status = SecItemUpdate(keychainQuery(account) as CFDictionary,
                                   [kSecValueData as String: data] as CFDictionary)
        if status != errSecSuccess && status != errSecItemNotFound {
            // Kept by an earlier build that this one may not change: replaced.
            SecItemDelete(keychainQuery(account) as CFDictionary)
            status = errSecItemNotFound
        }
        if status == errSecItemNotFound {
            var item = keychainQuery(account)
            item[kSecValueData as String] = data
            item[kSecAttrLabel as String] = keychainService
            status = SecItemAdd(item as CFDictionary, nil)
        }
        emit(status == errSecSuccess ? ["kept": true] : ["error": "the Keychain answered \(status)"])
    case ("delete", let account?):
        emit(["deleted": SecItemDelete(keychainQuery(account) as CFDictionary) == errSecSuccess])
    case ("list", _):
        var query = keychainQuery(nil)
        query[kSecReturnAttributes as String] = true
        query[kSecMatchLimit as String] = kSecMatchLimitAll
        var found: CFTypeRef?
        let status = SecItemCopyMatching(query as CFDictionary, &found)
        let items = status == errSecSuccess ? (found as? [[String: Any]] ?? []) : []
        if status != errSecSuccess && status != errSecItemNotFound {
            emit(["error": "the Keychain answered \(status)"])
            return
        }
        emit(["accounts": items.compactMap { $0[kSecAttrAccount as String] as? String }.sorted()])
    default:
        emit(["error": "keychain get|set|delete <account> or keychain list"])
    }
}

setvbuf(stdout, nil, _IOLBF, 0)
let arguments = CommandLine.arguments
switch arguments.count > 1 ? arguments[1] : "" {
case "ocr", "ocr-fast":
    ocr()
case "preview", "thumbnail":
    // Return pixels only. No PDF scripts, links or embedded files reach the web view.
    guard arguments.count == 3, let index = Int(arguments[2]), index > 0,
          let doc = PDFDocument(data: FileHandle.standardInput.readDataToEndOfFile()),
          !doc.isLocked, index <= doc.pageCount, let page = doc.page(at: index - 1),
          let image = render(page, longest: arguments[1] == "thumbnail" ? 160 : 2048),
          let data = NSBitmapImageRep(cgImage: image).representation(using: .png, properties: [:])
    else { exit(1) }
    FileHandle.standardOutput.write(Data("\(doc.pageCount)\n".utf8))
    FileHandle.standardOutput.write(data)
case "pdf" where arguments.count >= 3, "pdf-fast" where arguments.count >= 3:
    pdf(arguments[2], maxPages: Int(arguments.count > 3 ? arguments[3] : "500") ?? 500,
        readScans: arguments.count > 4 && arguments[4] == "1")
case "unlock" where arguments.count >= 4:
    unlock(arguments[2], to: arguments[3])
case "watch" where arguments.count >= 3:
    watch(Array(arguments.dropFirst(2)))
case "keychain" where arguments.count >= 3:
    keychain(arguments[2], arguments.count > 3 ? arguments[3] : nil)
default:
    FileHandle.standardError.write(("usage: files-helper ocr | preview <page> | pdf <path> <max> <0|1> | unlock <path> <out> | "
        + "watch <folder>... | keychain get|set|delete <account> | keychain list\n").data(using: .utf8)!)
    exit(2)
}
