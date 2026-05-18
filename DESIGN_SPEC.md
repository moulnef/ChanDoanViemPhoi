# Medical Dashboard - Design Specification

## 1. Overview
A professional medical imaging dashboard for analyzing X-ray images using AI. Designed for doctors and nurses with intuitive drag-and-drop interface and clear result visualization.

## 2. Key Features

### 2.1 Image Upload
- **Drag & Drop**: Main interaction method for file upload
- **Click to Browse**: Fallback option with file picker
- **Real-time Preview**: Shows selected image thumbnail immediately
- **File Validation**:
  - Supported: JPEG, PNG
  - Max size: 10MB
  - Auto-error if wrong format/size

### 2.2 Result Display
- **Side-by-side Layout**:
  - Left: Original uploaded X-ray image
  - Right: AI analysis results (segmentation + heatmap overlay)
- **Confidence Score**: Visual progress bar + percentage
- **Analysis Metadata**: Disease detection, severity, processing time
- **Export Options**: Download report (PDF/CSV) and segmentation image

### 2.3 Loading State
- Spinner animation during processing
- "Analyzing image..." message
- Processing time estimate
- Clean transition from upload → loading → result

### 2.4 Error Handling
- Validation for file type/size
- Network error messages
- Invalid image format alerts
- Clear error recovery (ability to try again)

---

## 3. Layout Architecture

### 3.1 Desktop (> 1024px)
```
┌─ Header (Full Width) ─────────────────────┐
│  Medical Imaging Dashboard                 │
└────────────────────────────────────────────┘

┌─ Main Content ─────────────────────────────┐
│  ┌─ Upload (40%) ─┐ ┌─ Results (60%) ─┐  │
│  │                │ │                  │  │
│  │  [Drop Zone]   │ │  [Result Image]  │  │
│  │                │ │  Confidence: 95% │  │
│  │  [Buttons]     │ │  [Details]       │  │
│  │                │ │  [Download]      │  │
│  └────────────────┘ └──────────────────┘  │
└────────────────────────────────────────────┘
```

### 3.2 Tablet (768px - 1024px)
- Stacked vertical layout
- Upload section first, results below
- Full-width panels

### 3.3 Mobile (< 768px)
- Single column
- Smaller font sizes
- Touch-friendly button sizes (min 44x44px)
- Collapsed metadata sections

---

## 4. Component Specifications

### 4.1 Upload Panel
```
Height: Flexible (min 300px)
Width: 40% (Desktop), 100% (Mobile)
Background: White
Border Radius: 8px
Padding: 1.5rem
Box Shadow: 0 2px 8px rgba(0,0,0,0.08)

Components:
├─ Title: "📁 Upload X-Ray Image"
├─ Drop Zone
│  ├─ Border: 3px dashed #DDD
│  ├─ Min-height: 300px
│  ├─ Hover state: Border becomes primary color
│  ├─ Drag-over: Background changes to light blue
│  ├─ Icon: 📷 (3rem)
│  └─ Text: "Drag and drop" + "or click to browse"
├─ File Info Box
│  ├─ Background: #F9F9F9
│  ├─ Shows: Formats, max size, recommendations
│  └─ Shows file size after selection
└─ Buttons
   ├─ Primary: "Upload Image" (Active) / "🚀 Analyze Image" (Has file)
   └─ Secondary: "Clear" (Disabled until file selected)
```

### 4.2 Result Panel
```
Height: Flexible (min 300px)
Width: 60% (Desktop), 100% (Mobile)
Background: White
Border Radius: 8px
Padding: 1.5rem
Box Shadow: 0 2px 8px rgba(0,0,0,0.08)

States:
├─ Empty: Shows placeholder "Upload an image..."
├─ Loading: Shows spinner + "Analyzing image..."
└─ Success: Shows image, confidence, details

Components:
├─ Title: "📊 Analysis Results"
├─ Image Container
│  ├─ Background: #F0F0F0
│  ├─ Max-height: 500px
│  ├─ Object-fit: contain
│  └─ Border-radius: 4px
├─ Confidence Score
│  ├─ Label: "Confidence Score"
│  ├─ Visual Bar:
│  │  ├─ Background: #E0E0E0
│  │  ├─ Fill: Gradient (Red → Yellow → Green)
│  │  ├─ Height: 24px
│  │  └─ Shows percentage text
│  └─ Percentage Display: Large bold number
├─ Analysis Details Table
│  ├─ Disease Detected
│  ├─ Severity Level
│  ├─ Processing Time
│  ├─ Model Version
│  └─ Analysis Time (Timestamp)
└─ Export Buttons
   ├─ Download Report (PDF/CSV)
   └─ Download Image (PNG/JPG)
```

### 4.3 Confidence Score Visualization

**Color Coding:**
```
0-33%   : Red (#CC0000)       - Low confidence / needs review
34-66%  : Yellow (#FFCC00)    - Medium confidence
67-100% : Green (#00AA00)     - High confidence / reliable
```

**Display:**
- Horizontal progress bar with gradient fill
- Percentage text displayed in top-right or center of bar
- Large percentage number on the right (1.5rem font)

---

## 5. Color Palette

| Element | Color | Hex | Usage |
|---------|-------|-----|-------|
| Primary | Medical Blue | #0066CC | Buttons, links, hover states |
| Success | Green | #00AA00 | Success messages, high confidence |
| Warning | Yellow | #FFCC00 | Medium confidence, warnings |
| Error | Red | #CC0000 | Errors, low confidence |
| Background | Light Gray | #F5F5F5 | Page background |
| Card Background | White | #FFFFFF | Panels, cards |
| Text | Dark Gray | #333333 | Main text |
| Text Secondary | Gray | #666666 | Labels, hints |
| Border | Light Gray | #DDDDDD | Dividers, borders |

---

## 6. Typography

| Element | Font | Size | Weight | Line Height |
|---------|------|------|--------|------------|
| Page Title | System Font | 2rem | 600 | 1.2 |
| Section Title | System Font | 1.3rem | 600 | 1.2 |
| Body Text | System Font | 0.95rem | 400 | 1.6 |
| Labels | System Font | 0.9rem | 600 | 1.4 |
| Small Text | System Font | 0.85rem | 400 | 1.4 |

**Font Stack:**
```
-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, Cantarell, sans-serif
```

---

## 7. Interactions & Animations

### 7.1 Transitions
- **Default Duration**: 0.3s ease
- **Loading Spinner**: 1s linear infinite
- **Confidence Bar Fill**: 0.5s ease

### 7.2 Hover States
```
Button (Primary):
├─ Background: Darker shade
├─ Box Shadow: 0 4px 12px rgba(primary, 0.3)
└─ Cursor: pointer

Drop Zone:
├─ Border Color: Primary
├─ Background: Light blue
└─ Cursor: pointer
```

### 7.3 Drag-Over State
```
Drop Zone (Drag Over):
├─ Border Color: Primary
├─ Background: Lighter blue
└─ Transform: scale(1.02)
```

---

## 8. User Flows

### 8.1 Happy Path: Image Upload → Analysis
```
1. User lands on dashboard
   └─ Sees empty state "Upload an image to see results"

2. User selects/drags image
   └─ Preview shows immediately
   └─ Upload button becomes active

3. User clicks "Analyze Image"
   └─ Result panel shows loading spinner
   └─ Processing message displayed

4. Analysis completes
   └─ Result image displays
   └─ Confidence score animates to final %
   └─ Details populated
   └─ Success message appears (3s)

5. User can download or upload new image
```

### 8.2 Error Path: Invalid File
```
1. User selects invalid file
   └─ Red error alert shows
   └─ Error auto-dismisses after 4s
   └─ Upload button remains disabled

2. User can retry or try different file
```

---

## 9. Accessibility Requirements

### 9.1 WCAG 2.1 AA Compliance
- [ ] Color contrast ratio ≥ 4.5:1 for normal text
- [ ] Color contrast ratio ≥ 3:1 for large text
- [ ] Not relying on color alone for information
- [ ] Keyboard navigation fully functional
- [ ] Focus indicators visible
- [ ] ARIA labels on interactive elements

### 9.2 Screen Reader Support
```html
<!-- Example -->
<div role="button" 
     aria-label="Upload X-ray image"
     aria-describedby="drop-zone-hint">
```

### 9.3 Keyboard Navigation
- Tab: Navigate between interactive elements
- Enter/Space: Activate buttons
- Escape: Close dialogs/alerts

---

## 10. Responsive Breakpoints

```
Desktop:  ≥ 1024px    (2-column layout)
Tablet:   768px-1023px (1-column stacked)
Mobile:   < 768px     (1-column full-width)

Adjustments:
├─ Desktop: 1400px max-width container
├─ Tablet: No max-width restriction
└─ Mobile: 100vw with padding
```

---

## 11. Performance Considerations

### 11.1 Image Optimization
- Lazy load result images
- Compress preview thumbnails
- Max display size: 500px height
- Progressive loading indicator

### 11.2 File Size Limits
- Client-side validation: 10MB max
- Supported formats: JPEG, PNG
- Recommended: High-contrast medical images

### 11.3 Loading Optimization
- Show loading state immediately (UX best practice)
- Simulate 2000ms processing delay (for now with Mock API)
- Cache results if user uploads same image again

---

## 12. Future Enhancements

- [ ] Dark mode toggle
- [ ] Image zoom controls
- [ ] Heatmap intensity slider
- [ ] PDF report generation
- [ ] Analysis history/batch processing
- [ ] Comparison of multiple images
- [ ] Confidence threshold settings
- [ ] Multi-language support (Vietnamese/English)
- [ ] Accessibility audit and refinement

---

## 13. Testing Checklist

### 13.1 Functional Testing
- [ ] Drag & drop file upload works
- [ ] Click to browse works
- [ ] File validation rejects invalid files
- [ ] Preview shows correct image
- [ ] Clear button resets UI
- [ ] Analysis simulation works
- [ ] Error messages display correctly
- [ ] Success messages display correctly

### 13.2 UI/UX Testing
- [ ] Layout looks good on desktop (1920px)
- [ ] Layout looks good on tablet (768px)
- [ ] Layout looks good on mobile (375px)
- [ ] Hover states visible
- [ ] Animations smooth
- [ ] Text readable in all states
- [ ] Colors accessible (WCAG AA)

### 13.3 Edge Cases
- [ ] Very small images
- [ ] Very large images (just under 10MB)
- [ ] Unusual aspect ratios
- [ ] Repeated uploads
- [ ] Rapid uploads/clears

---

## 14. API Integration (Phase 2)

When connecting to Backend API:

```python
# Expected API Endpoint
POST /api/analyze
Content-Type: multipart/form-data

Body:
- image: <File>

Response:
{
  "success": true,
  "data": {
    "segmentation_image_url": "...",
    "confidence": 0.95,
    "disease_detected": "Pneumonia",
    "severity": "High",
    "processing_time": 2.3,
    "model_version": "u-net-v1.0",
    "timestamp": "2024-05-18T10:30:00Z"
  }
}
```

---

## 15. Design Files Reference

- Wireframe: `WIREFRAME.md` (ASCII layout)
- Prototype: `index.html` (Interactive HTML/CSS/JS)
- This Spec: `DESIGN_SPEC.md` (Detailed specifications)
