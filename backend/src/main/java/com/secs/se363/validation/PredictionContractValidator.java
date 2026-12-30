package com.secs.se363.validation;

import com.secs.se363.dto.PredictionContractDtos.CheckDto;
import com.secs.se363.dto.PredictionContractDtos.EvidenceDto;
import com.secs.se363.dto.PredictionContractDtos.PredictionEventRequest;
import com.secs.se363.model.HitlEnums;
import java.net.URI;
import java.time.OffsetDateTime;
import java.time.format.DateTimeParseException;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import org.springframework.stereotype.Component;

/**
 * Semantic validator matching `contracts/prediction-event.schema.json` v0.1.0 rules.
 */
@Component
public class PredictionContractValidator {

    private static final Set<String> VALID_CHECK_TYPES = Set.of(
        "metadata_mismatch",
        "prohibited_claim",
        "exaggerated_claim"
    );
    private static final Set<String> VALID_EVIDENCE_SOURCES = Set.of(
        "post_text",
        "ocr_text",
        "transcript_text",
        "metadata",
        "external_reference"
    );

    public OffsetDateTime validateAndParseProcessedAt(PredictionEventRequest req) {
        if (!req.getUnknownFields().isEmpty()) {
            throw new ContractValidationException("Unknown prediction event fields: " + req.getUnknownFields());
        }
        if (!"0.1.0".equals(req.getSchemaVersion())) {
            throw new ContractValidationException("schema_version must be '0.1.0'");
        }
        if (req.getModelVersion() != null && req.getModelVersion().isBlank()) {
            throw new ContractValidationException("model_version must be omitted or non-empty");
        }
        if (req.getProcessingTimeMs() != null && req.getProcessingTimeMs() < 0) {
            throw new ContractValidationException("processing_time_ms must be >= 0");
        }

        OffsetDateTime processedAt;
        try {
            processedAt = OffsetDateTime.parse(req.getProcessedAt());
        } catch (DateTimeParseException ex) {
            throw new ContractValidationException("processed_at must be an RFC3339 date-time with timezone");
        }

        HitlEnums.InferenceStatus infStatus;
        try {
            infStatus = HitlEnums.InferenceStatus.valueOf(req.getInferenceStatus());
        } catch (IllegalArgumentException ex) {
            throw new ContractValidationException("Invalid inference_status: " + req.getInferenceStatus());
        }

        if (req.getError() != null && !req.getError().getUnknownFields().isEmpty()) {
            throw new ContractValidationException("Unknown error fields: " + req.getError().getUnknownFields());
        }

        List<CheckDto> checks = req.getChecks();
        if (checks.size() > 3) {
            throw new ContractValidationException("checks may contain at most 3 items");
        }

        Set<String> seenTypes = new HashSet<>();
        int completedCount = 0;
        int errorCheckCount = 0;
        for (CheckDto check : checks) {
            if (!check.getUnknownFields().isEmpty()) {
                throw new ContractValidationException("Unknown check fields: " + check.getUnknownFields());
            }
            if (!VALID_CHECK_TYPES.contains(check.getType())) {
                throw new ContractValidationException("Invalid check.type: " + check.getType());
            }
            if (!seenTypes.add(check.getType())) {
                throw new ContractValidationException("Duplicate check.type: " + check.getType());
            }
            HitlEnums.CheckStatus checkStatus;
            try {
                checkStatus = HitlEnums.CheckStatus.valueOf(check.getStatus());
            } catch (IllegalArgumentException ex) {
                throw new ContractValidationException("Invalid check.status: " + check.getStatus());
            }
            if (check.getReason() != null && check.getReason().isBlank()) {
                throw new ContractValidationException("check.reason must be omitted or non-empty");
            }
            if (check.getConfidence() != null) {
                if (checkStatus == HitlEnums.CheckStatus.ERROR) {
                    throw new ContractValidationException("check.confidence is forbidden when check.status is ERROR");
                }
                if (check.getConfidence() < 0.0 || check.getConfidence() > 1.0) {
                    throw new ContractValidationException("check.confidence must be in [0, 1]");
                }
            }
            if (checkStatus == HitlEnums.CheckStatus.ERROR) {
                errorCheckCount++;
            } else {
                completedCount++;
            }

            for (EvidenceDto ev : check.getEvidence()) {
                if (!ev.getUnknownFields().isEmpty()) {
                    throw new ContractValidationException("Unknown evidence fields: " + ev.getUnknownFields());
                }
                if (!VALID_EVIDENCE_SOURCES.contains(ev.getSource())) {
                    throw new ContractValidationException("Invalid evidence.source: " + ev.getSource());
                }
                if (ev.getClaimId() != null && (ev.getClaimId().isBlank() || ev.getClaimId().length() > 64)) {
                    throw new ContractValidationException("evidence.claim_id must be omitted or 1 to 64 characters");
                }
                if (ev.getLabel() != null) {
                    try {
                        HitlEnums.HitlDecisionLabel.valueOf(ev.getLabel());
                    } catch (IllegalArgumentException ex) {
                        throw new ContractValidationException("Invalid evidence.label: " + ev.getLabel());
                    }
                }
                if (ev.getReason() != null && ev.getReason().isBlank()) {
                    throw new ContractValidationException("evidence.reason must be omitted or non-empty");
                }
                if (ev.getFieldName() != null && ev.getFieldName().isBlank()) {
                    throw new ContractValidationException("evidence.field_name must be omitted or non-empty");
                }
                if (ev.getRegulationReference() != null && ev.getRegulationReference().isBlank()) {
                    throw new ContractValidationException("evidence.regulation_reference must be omitted or non-empty");
                }
                if (ev.getReferenceUrl() != null) {
                    validateAbsoluteUri(ev.getReferenceUrl());
                }
            }
        }

        if (infStatus == HitlEnums.InferenceStatus.SUCCESS) {
            if (req.getError() != null) {
                throw new ContractValidationException("error must be absent when inference_status is SUCCESS");
            }
            if (checks.size() != 3 || errorCheckCount > 0) {
                throw new ContractValidationException("SUCCESS requires all 3 check types without ERROR status");
            }
        } else if (infStatus == HitlEnums.InferenceStatus.PARTIAL) {
            if (completedCount == 0 || errorCheckCount == 0) {
                throw new ContractValidationException("PARTIAL requires at least one completed check and one ERROR check");
            }
        } else if (infStatus == HitlEnums.InferenceStatus.FAILED) {
            if (req.getError() == null) {
                throw new ContractValidationException("error is required when inference_status is FAILED");
            }
            if (!checks.isEmpty()) {
                throw new ContractValidationException("checks must be empty when inference_status is FAILED");
            }
        }

        return processedAt;
    }

    private void validateAbsoluteUri(String url) {
        try {
            URI uri = URI.create(url);
            if (!uri.isAbsolute() || uri.getScheme() == null) {
                throw new ContractValidationException("evidence.reference_url must be an absolute URI: " + url);
            }
        } catch (IllegalArgumentException ex) {
            throw new ContractValidationException("Invalid evidence.reference_url: " + url);
        }
    }
}
