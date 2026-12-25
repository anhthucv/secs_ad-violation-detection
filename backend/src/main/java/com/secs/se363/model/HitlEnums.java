package com.secs.se363.model;

import com.fasterxml.jackson.annotation.JsonCreator;
import com.fasterxml.jackson.annotation.JsonValue;

public final class HitlEnums {

    private HitlEnums() {}

    public enum InferenceStatus {
        SUCCESS,
        PARTIAL,
        FAILED
    }

    public enum CheckType {
        METADATA_MISMATCH("metadata_mismatch"),
        PROHIBITED_CLAIM("prohibited_claim"),
        EXAGGERATED_CLAIM("exaggerated_claim");

        private final String wireValue;

        CheckType(String wireValue) {
            this.wireValue = wireValue;
        }

        @JsonValue
        public String getWireValue() {
            return wireValue;
        }

        @JsonCreator
        public static CheckType fromWire(String raw) {
            if (raw == null) {
                return null;
            }
            for (CheckType type : values()) {
                if (type.wireValue.equalsIgnoreCase(raw.trim())) {
                    return type;
                }
            }
            throw new IllegalArgumentException("Unsupported check.type: " + raw);
        }
    }

    public enum CheckStatus {
        FLAGGED,
        NOT_FLAGGED,
        INDETERMINATE,
        ERROR
    }

    public enum TriageStatus {
        FLAGGED,
        INDETERMINATE,
        NOT_FLAGGED,
        ERROR
    }

    public enum ReviewState {
        PENDING_REVIEW,
        IN_REVIEW,
        REVIEWED,
        AUTO_CLEARED
    }

    public enum HitlDecisionLabel {
        PROHIBITED_MEDICAL_CLAIM,
        EXAGGERATED_ABSOLUTE_CLAIM,
        MISLEADING_AUTHORITY_ENDORSEMENT,
        METADATA_MISMATCH_OR_UNVERIFIED_REG,
        COMPLIANT,
        NEI
    }
}
