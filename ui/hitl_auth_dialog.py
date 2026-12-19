"""
Project Ultron v4.0 - Human-in-the-Loop (HITL) Authorization Dialog
Coordinate-fenced voice passphrase and cryptographic PIN authentication modal for Tier-2 gates.
"""

import sys
import hashlib
import logging
from typing import Tuple, Optional
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QLabel, QLineEdit, QPushButton, QHBoxLayout, QApplication
)

from config.settings import settings
from core.state_machine import state_machine, AgentState
from core.audit_ledger import audit_ledger

logger = logging.getLogger("Ultron.HITLAuthDialog")


class HITLAuthDialog(QDialog):
    """Secure confirmation modal requiring spoken phrase 'Authorize execution' or cryptographic PIN."""

    def __init__(self, action_description: str, risk_reason: str, parent=None) -> None:
        super().__init__(parent)
        self.action_description = action_description
        self.risk_reason = risk_reason
        self.is_authorized = False

        self.setWindowTitle("ULTRON TIER-2 SECURITY GATE")
        self.setWindowFlags(Qt.WindowStaysOnTopHint | Qt.Dialog | Qt.CustomizeWindowHint | Qt.WindowTitleHint)
        self.setFixedSize(480, 260)
        self.setStyleSheet("""
            QDialog {
                background-color: #12151c;
                border: 2px solid #b4141e;
                border-radius: 8px;
            }
            QLabel {
                color: #e0e6ed;
                font-family: 'Segoe UI';
            }
            QLineEdit {
                background-color: #1c212c;
                border: 1px solid #485366;
                border-radius: 4px;
                color: #ffffff;
                font-size: 14px;
                padding: 6px;
            }
            QPushButton {
                border-radius: 4px;
                font-family: 'Segoe UI';
                font-weight: bold;
                padding: 8px 16px;
                font-size: 12px;
            }
            QPushButton#btnAuth {
                background-color: #b4141e;
                color: white;
            }
            QPushButton#btnAuth:hover {
                background-color: #d41824;
            }
            QPushButton#btnReject {
                background-color: #2b3240;
                color: #b0bac8;
            }
            QPushButton#btnReject:hover {
                background-color: #3b4557;
            }
        """)

        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        layout.setContentsMargins(20, 20, 20, 20)

        # Title
        title_label = QLabel("CRITICAL ACTION AUTHORIZATION REQUIRED")
        title_label.setStyleSheet("color: #ff3344; font-weight: bold; font-size: 14px;")
        layout.addWidget(title_label)

        # Action description (sanitized so hidden bidi/zero-width overrides cannot spoof preview)
        from security.action_firewall import visible_sanitized_preview

        safe_desc = visible_sanitized_preview(self.action_description)
        safe_reason = visible_sanitized_preview(self.risk_reason)
        desc_label = QLabel(f"Target: {safe_desc}\nReason: {safe_reason}")
        desc_label.setWordWrap(True)
        desc_label.setStyleSheet("font-size: 12px; color: #cfd8dc;")
        layout.addWidget(desc_label)

        # Instructions
        prompt_label = QLabel("Vocalize 'Authorize execution' or enter override PIN:")
        prompt_label.setStyleSheet("font-size: 11px; color: #90a4ae;")
        layout.addWidget(prompt_label)

        # PIN input
        self.pin_input = QLineEdit(self)
        self.pin_input.setEchoMode(QLineEdit.Password)
        self.pin_input.setPlaceholderText("Enter 4-digit PIN")
        self.pin_input.returnPressed.connect(self._verify_pin)
        layout.addWidget(self.pin_input)

        # Buttons
        btn_layout = QHBoxLayout()
        self.reject_btn = QPushButton("Reject & Abort", self)
        self.reject_btn.setObjectName("btnReject")
        self.reject_btn.clicked.connect(self._reject_action)

        self.auth_btn = QPushButton("Authorize Action", self)
        self.auth_btn.setObjectName("btnAuth")
        self.auth_btn.clicked.connect(self._verify_pin)

        btn_layout.addWidget(self.reject_btn)
        btn_layout.addWidget(self.auth_btn)
        layout.addLayout(btn_layout)

    def _verify_pin(self) -> None:
        """Compares SHA-256 hash of entered PIN against settings.PIN_SHA256."""
        entered = self.pin_input.text().strip()
        hashed = hashlib.sha256(entered.encode("utf-8")).hexdigest()
        if hashed.lower() == settings.PIN_SHA256.lower():
            self.is_authorized = True
            logger.info("Human authorization PIN verified successfully.")
            audit_ledger.record_entry(
                event_type="HITL_AUTHORIZED",
                action_name=self.action_description,
                risk_tier=2,
                payload={"reason": self.risk_reason, "method": "PIN"},
                status="AUTHORIZED"
            )
            self.accept()
        else:
            self.pin_input.clear()
            self.pin_input.setPlaceholderText("INVALID PIN - Try Again")
            logger.warning("Invalid PIN entered in HITL gate.")

    def _reject_action(self) -> None:
        """Explicitly cancels the gated action."""
        self.is_authorized = False
        logger.info("Human authorization rejected by operator.")
        audit_ledger.record_entry(
            event_type="HITL_REJECTED",
            action_name=self.action_description,
            risk_tier=2,
            payload={"reason": self.risk_reason, "method": "MANUAL_REJECT"},
            status="REJECTED"
        )
        self.reject()


def request_human_authorization(action_desc: str, risk_reason: str) -> bool:
    """
    Spawns the modal dialog, sets state to WAITING_CONFIRMATION, and blocks until
    operator authorizes or rejects.
    """
    prev_state = state_machine.current_state
    state_machine.transition_to(AgentState.WAITING_CONFIRMATION, reason="Tier-2 Gate Triggered")

    app = QApplication.instance()
    owns_app = False
    if not app:
        app = QApplication(sys.argv)
        owns_app = True

    dialog = HITLAuthDialog(action_desc, risk_reason)
    dialog.exec()
    authorized = dialog.is_authorized

    state_machine.transition_to(prev_state, reason="HITL resolution")
    return authorized
