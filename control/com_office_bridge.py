"""
Project Ultron v4.0 - Microsoft Office & Windows Explorer COM Bridge
Direct object-level automation (<30ms, zero vision needed) for Excel spreadsheets,
Word documents, PowerPoint decks, Outlook emails, and File Explorer.
"""

import sys
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional

logger = logging.getLogger("Ultron.COMOfficeBridge")


class COMOfficeBridge:
    """Automates Microsoft Office applications and Windows Explorer via Win32 COM interfaces."""

    def __init__(self) -> None:
        self.win32com_available = False
        if sys.platform == "win32":
            try:
                import win32com.client
                self.win32com_available = True
            except ImportError:
                pass

    def excel_write_cells(self, file_path: Path, sheet_name: str, data: Dict[str, Any]) -> bool:
        """
        Directly writes key-value pairs (e.g. {'A1': 'Title', 'B2': 42}) into an Excel workbook.
        """
        if not self.win32com_available:
            return False
        try:
            import win32com.client
            excel = win32com.client.Dispatch("Excel.Application")
            excel.Visible = False
            excel.DisplayAlerts = False

            if file_path.exists():
                wb = excel.Workbooks.Open(str(file_path.resolve()))
            else:
                wb = excel.Workbooks.Add()

            ws = wb.Worksheets(sheet_name) if sheet_name else wb.ActiveSheet
            for cell_coord, val in data.items():
                ws.Range(cell_coord).Value = val

            if file_path.exists():
                wb.Save()
            else:
                wb.SaveAs(str(file_path.resolve()))
            wb.Close()
            excel.Quit()
            logger.info("Successfully updated Excel workbook: %s", file_path.name)
            return True
        except Exception as exc:
            logger.error("COM Excel automation error: %s", exc)
            return False

    def word_create_document(self, file_path: Path, title: str, paragraphs: List[str]) -> bool:
        """Creates a Microsoft Word document, adds heading and paragraphs, and saves."""
        if not self.win32com_available:
            return False
        try:
            import win32com.client
            word = win32com.client.Dispatch("Word.Application")
            word.Visible = False
            word.DisplayAlerts = False

            doc = word.Documents.Add()
            if title:
                heading = doc.Paragraphs.Add()
                heading.Range.Text = title
                heading.Range.Font.Size = 18
                heading.Range.Font.Bold = True
                heading.Range.InsertParagraphAfter()

            for p_text in paragraphs:
                p = doc.Paragraphs.Add()
                p.Range.Text = p_text
                p.Range.Font.Size = 11
                p.Range.InsertParagraphAfter()

            doc.SaveAs2(str(file_path.resolve()))
            doc.Close()
            word.Quit()
            logger.info("Successfully created Word document: %s", file_path.name)
            return True
        except Exception as exc:
            logger.error("COM Word automation error: %s", exc)
            return False

    def powerpoint_create_presentation(self, file_path: Path, slides_data: List[Dict[str, Any]]) -> bool:
        """Creates a PowerPoint presentation with titled slides and bullet points."""
        if not self.win32com_available:
            return False
        try:
            import win32com.client
            ppt = win32com.client.Dispatch("PowerPoint.Application")
            prs = ppt.Presentations.Add()

            for slide_info in slides_data:
                # 2 = ppLayoutText (Title and text)
                slide = prs.Slides.Add(prs.Slides.Count + 1, 2)
                slide.Shapes.Title.TextFrame.TextRange.Text = slide_info.get("title", "")
                body_shape = slide.Shapes.Placeholders(2)
                body_text = "\n".join(slide_info.get("bullets", []))
                body_shape.TextFrame.TextRange.Text = body_text

            prs.SaveAs(str(file_path.resolve()))
            prs.Close()
            ppt.Quit()
            logger.info("Successfully created PowerPoint presentation: %s", file_path.name)
            return True
        except Exception as exc:
            logger.error("COM PowerPoint automation error: %s", exc)
            return False

    def outlook_draft_email(self, to: str, subject: str, body: str) -> bool:
        """Drafts an email in Microsoft Outlook without sending."""
        if not self.win32com_available:
            return False
        try:
            import win32com.client
            outlook = win32com.client.Dispatch("Outlook.Application")
            # 0 = olMailItem
            mail = outlook.CreateItem(0)
            mail.To = to
            mail.Subject = subject
            mail.Body = body
            mail.Save()
            logger.info("Successfully drafted Outlook email to: %s", to)
            return True
        except Exception as exc:
            logger.error("COM Outlook email drafting error: %s", exc)
            return False


com_office_bridge = COMOfficeBridge()
