import { jsPDF } from "jspdf";
import autoTable from "jspdf-autotable";
import { DEVELOPERS } from "../data/developers";

export function downloadScreeningPdf({ result, inputs, schema, modelCard }) {
  const doc = new jsPDF({ unit: "pt", format: "a4" });
  const pageWidth = doc.internal.pageSize.getWidth();
  const pageHeight = doc.internal.pageSize.getHeight();
  const margin = 40;
  const now = new Date();
  const reportId = `MD-${now.getFullYear()}${String(now.getMonth() + 1).padStart(2, "0")}${String(
    now.getDate()
  ).padStart(2, "0")}-${Math.random().toString(36).slice(2, 7).toUpperCase()}`;

  // Header band
  doc.setFillColor(13, 148, 136);
  doc.rect(0, 0, pageWidth, 86, "F");

  doc.setTextColor(255, 255, 255);
  doc.setFont("helvetica", "bold");
  doc.setFontSize(20);
  doc.text("MedDetectives", margin, 36);

  doc.setFont("helvetica", "normal");
  doc.setFontSize(11);
  doc.text("Clinical ML Risk Screening Report", margin, 56);

  doc.setFontSize(9);
  doc.text(`Report ID: ${reportId}`, pageWidth - margin, 36, { align: "right" });
  doc.text(`Generated: ${now.toISOString().replace("T", " ").slice(0, 19)} UTC`, pageWidth - margin, 52, {
    align: "right",
  });
  doc.text(`Module: ${result.display_name}`, pageWidth - margin, 68, { align: "right" });

  let y = 112;

  // Risk summary card
  const riskColors = {
    Low: { bg: [236, 253, 245], border: [16, 185, 129], fg: [6, 95, 70] },
    Moderate: { bg: [255, 251, 235], border: [245, 158, 11], fg: [146, 64, 14] },
    High: { bg: [254, 242, 242], border: [239, 68, 68], fg: [153, 27, 27] },
  };
  const palette = riskColors[result.risk_level] || riskColors.Moderate;

  doc.setFillColor(...palette.bg);
  doc.setDrawColor(...palette.border);
  doc.setLineWidth(1.2);
  doc.roundedRect(margin, y, pageWidth - margin * 2, 76, 8, 8, "FD");

  doc.setTextColor(...palette.fg);
  doc.setFont("helvetica", "bold");
  doc.setFontSize(16);
  doc.text(`${result.label}`, margin + 16, y + 28);

  doc.setFont("helvetica", "normal");
  doc.setFontSize(10);
  doc.text(`Risk Tier: ${result.risk_level} Risk`, margin + 16, y + 46);
  doc.text(
    `Model: ${result.model_name}  |  Calibration: ${modelCard?.calibration_method || "CV"}  |  Threshold: ${result.threshold.toFixed(2)}`,
    margin + 16,
    y + 62
  );

  const pct = (result.probability * 100).toFixed(1);
  doc.setFont("helvetica", "bold");
  doc.setFontSize(26);
  doc.text(`${pct}%`, pageWidth - margin - 16, y + 36, { align: "right" });
  doc.setFont("helvetica", "normal");
  doc.setFontSize(9);
  doc.text("Calibrated Risk", pageWidth - margin - 16, y + 54, { align: "right" });

  y += 96;

  // Drift warnings if any
  if (result.drift_warnings?.length > 0) {
    doc.setFillColor(255, 247, 237);
    doc.setDrawColor(234, 88, 12);
    doc.setLineWidth(0.8);
    const boxHeight = 28 + result.drift_warnings.length * 14;
    doc.roundedRect(margin, y, pageWidth - margin * 2, boxHeight, 6, 6, "FD");
    doc.setTextColor(154, 52, 18);
    doc.setFont("helvetica", "bold");
    doc.setFontSize(10);
    doc.text("Out-of-Distribution Input Warnings", margin + 12, y + 17);
    doc.setFont("helvetica", "normal");
    doc.setFontSize(8.5);
    result.drift_warnings.forEach((w, idx) => {
      doc.text(`• ${w}`, margin + 12, y + 32 + idx * 14);
    });
    y += boxHeight + 16;
  }

  // Top contributing features
  if (result.top_features?.length > 0) {
    doc.setTextColor(15, 23, 42);
    doc.setFont("helvetica", "bold");
    doc.setFontSize(12);
    doc.text("Key Contributing Features", margin, y);

    autoTable(doc, {
      startY: y + 8,
      margin: { left: margin, right: margin },
      head: [["Feature", "Input Value", "Local Impact"]],
      body: result.top_features.map((f) => [
        String(f.feature ?? ""),
        String(f.value ?? ""),
        f.impact !== undefined ? String(f.impact) : String(f.direction ?? "—"),
      ]),
      styles: { fontSize: 9, cellPadding: 5 },
      headStyles: { fillColor: [15, 23, 42], textColor: 255 },
      alternateRowStyles: { fillColor: [248, 250, 252] },
    });
    y = doc.lastAutoTable.finalY + 20;
  }

  // Patient clinical inputs table
  doc.setTextColor(15, 23, 42);
  doc.setFont("helvetica", "bold");
  doc.setFontSize(12);
  doc.text("Patient Clinical Inputs", margin, y);

  const labelMap = new Map((schema?.features || []).map((f) => [f.name, f.label]));
  const inputRows = Object.entries(inputs || {}).map(([key, val]) => [
    labelMap.get(key) || key,
    String(val),
  ]);

  autoTable(doc, {
    startY: y + 8,
    margin: { left: margin, right: margin },
    head: [["Measurement", "Entered Value"]],
    body: inputRows,
    styles: { fontSize: 8.5, cellPadding: 4.5 },
    headStyles: { fillColor: [13, 148, 136], textColor: 255 },
    alternateRowStyles: { fillColor: [248, 250, 252] },
  });

  // Model provenance & disclaimer footer on last page
  const footerY = pageHeight - 66;
  doc.setDrawColor(226, 232, 240);
  doc.line(margin, footerY, pageWidth - margin, footerY);

  doc.setTextColor(100, 116, 139);
  doc.setFont("helvetica", "bold");
  doc.setFontSize(8);
  doc.text("Research & Screening Disclaimer:", margin, footerY + 14);
  doc.setFont("helvetica", "normal");
  doc.text(
    "MedDetectives provides ML-based risk estimates for educational and screening support only. It is NOT a medical diagnosis.",
    margin,
    footerY + 26
  );

  const teamLine = DEVELOPERS.map((d) => d.name).join(" • ");
  doc.text(
    `Final Year Project — Narula Institute of Technology (IJCRT2406719)  |  Built by: ${teamLine}`,
    margin,
    footerY + 40
  );

  if (modelCard?.model_sha256) {
    doc.text(
      `Artifact SHA-256: ${String(modelCard.model_sha256).slice(0, 20)}...`,
      pageWidth - margin,
      footerY + 40,
      { align: "right" }
    );
  }

  doc.save(`meddetectives-${result.disease_key}-report-${reportId}.pdf`);
}
