package com.secs.se363.service;

import com.secs.se363.dto.HitlApiDtos.AuditLogResponse;
import com.secs.se363.dto.HitlApiDtos.CheckView;
import com.secs.se363.dto.HitlApiDtos.DashboardStatsResponse;
import com.secs.se363.dto.HitlApiDtos.HitlReviewRequest;
import com.secs.se363.dto.HitlApiDtos.HitlReviewResponse;
import com.secs.se363.dto.HitlApiDtos.IngestResult;
import com.secs.se363.dto.HitlApiDtos.PredictionEventResponse;
import com.secs.se363.dto.PredictionContractDtos.CheckDto;
import com.secs.se363.dto.PredictionContractDtos.EvidenceDto;
import com.secs.se363.dto.PredictionContractDtos.PredictionEventRequest;
import com.secs.se363.model.HitlAuditLogEntity;
import com.secs.se363.model.HitlEnums;
import com.secs.se363.model.HitlReviewEntity;
import com.secs.se363.model.PredictionCheckEntity;
import com.secs.se363.model.PredictionEventEntity;
import com.secs.se363.repository.HitlAuditLogRepository;
import com.secs.se363.repository.HitlReviewRepository;
import com.secs.se363.repository.PredictionEventRepository;
import com.secs.se363.validation.PredictionContractValidator;
import jakarta.persistence.criteria.Predicate;
import java.time.OffsetDateTime;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import org.springframework.data.domain.Page;
import org.springframework.data.domain.PageRequest;
import org.springframework.data.domain.Sort;
import org.springframework.data.jpa.domain.Specification;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;
import tools.jackson.core.type.TypeReference;
import tools.jackson.databind.ObjectMapper;

@Service
public class PredictionHitlService {

    private static final TypeReference<List<EvidenceDto>> EVIDENCE_LIST_TYPE = new TypeReference<>() {};

    private final PredictionEventRepository eventRepository;
    private final HitlReviewRepository reviewRepository;
    private final HitlAuditLogRepository auditLogRepository;
    private final PredictionContractValidator validator;
    private final ObjectMapper objectMapper;

    public PredictionHitlService(
        PredictionEventRepository eventRepository,
        HitlReviewRepository reviewRepository,
        HitlAuditLogRepository auditLogRepository,
        PredictionContractValidator validator,
        ObjectMapper objectMapper
    ) {
        this.eventRepository = eventRepository;
        this.reviewRepository = reviewRepository;
        this.auditLogRepository = auditLogRepository;
        this.validator = validator;
        this.objectMapper = objectMapper;
    }

    @Transactional
    public IngestResult ingestPredictionEvent(PredictionEventRequest req) {
        OffsetDateTime processedAt = validator.validateAndParseProcessedAt(req);

        Optional<PredictionEventEntity> existing = eventRepository.findByEventId(req.getEventId());
        if (existing.isPresent()) {
            return new IngestResult(false, toEventResponse(existing.get()));
        }

        HitlEnums.InferenceStatus infStatus = HitlEnums.InferenceStatus.valueOf(req.getInferenceStatus());
        HitlEnums.TriageStatus triageStatus = computeTriageStatus(infStatus, req.getChecks());
        HitlEnums.ReviewState initialReviewState = triageStatus == HitlEnums.TriageStatus.NOT_FLAGGED
            ? HitlEnums.ReviewState.AUTO_CLEARED
            : HitlEnums.ReviewState.PENDING_REVIEW;

        PredictionEventEntity entity = new PredictionEventEntity();
        entity.setEventId(req.getEventId());
        entity.setSchemaVersion(req.getSchemaVersion());
        entity.setSourceEventId(req.getSourceEventId());
        entity.setPostId(req.getPostId());
        entity.setReplayRunId(req.getReplayRunId());
        entity.setInferenceStatus(infStatus);
        entity.setModelVersion(req.getModelVersion());
        entity.setProcessedAt(processedAt);
        entity.setProcessingTimeMs(req.getProcessingTimeMs());
        if (req.getError() != null) {
            entity.setErrorCode(req.getError().getCode());
            entity.setErrorMessage(req.getError().getMessage());
        }
        entity.setOverallTriageStatus(triageStatus);
        entity.setReviewState(initialReviewState);
        entity.setRawPayload(objectMapper.writeValueAsString(req));

        for (CheckDto c : req.getChecks()) {
            PredictionCheckEntity checkEntity = new PredictionCheckEntity();
            checkEntity.setCheckType(c.getType());
            checkEntity.setStatus(HitlEnums.CheckStatus.valueOf(c.getStatus()));
            checkEntity.setConfidence(c.getConfidence());
            checkEntity.setReason(c.getReason());
            checkEntity.setEvidenceJson(objectMapper.writeValueAsString(c.getEvidence()));
            entity.addCheck(checkEntity);
        }

        PredictionEventEntity saved = eventRepository.save(entity);
        recordAudit(
            "prediction_event",
            saved.getEventId(),
            "INGEST_PREDICTION",
            "ai-worker",
            null,
            Map.of(
                "event_id", saved.getEventId(),
                "post_id", saved.getPostId(),
                "inference_status", saved.getInferenceStatus().name(),
                "overall_triage_status", saved.getOverallTriageStatus().name(),
                "review_state", saved.getReviewState().name()
            )
        );
        return new IngestResult(true, toEventResponse(saved));
    }

    @Transactional(readOnly = true)
    public Page<PredictionEventResponse> listEvents(
        HitlEnums.TriageStatus triageStatus,
        HitlEnums.ReviewState reviewState,
        String postId,
        boolean queueOnly,
        int page,
        int size
    ) {
        String cleanPostId = (postId == null || postId.isBlank()) ? null : postId.trim();
        Specification<PredictionEventEntity> spec = (root, query, cb) -> {
            List<Predicate> predicates = new ArrayList<>();
            if (triageStatus != null) {
                predicates.add(cb.equal(root.get("overallTriageStatus"), triageStatus));
            }
            if (reviewState != null) {
                predicates.add(cb.equal(root.get("reviewState"), reviewState));
            }
            if (cleanPostId != null) {
                String pattern = "%" + cleanPostId.toLowerCase(Locale.ROOT) + "%";
                predicates.add(cb.like(cb.lower(root.get("postId")), pattern));
            }
            if (queueOnly) {
                predicates.add(
                    root.get("overallTriageStatus").in(
                        HitlEnums.TriageStatus.FLAGGED,
                        HitlEnums.TriageStatus.INDETERMINATE
                    )
                );
            }
            return predicates.isEmpty() ? cb.conjunction() : cb.and(predicates.toArray(new Predicate[0]));
        };
        PageRequest pageable = PageRequest.of(
            Math.max(0, page),
            Math.min(100, Math.max(1, size)),
            Sort.by(Sort.Order.desc("processedAt"), Sort.Order.desc("id"))
        );
        Page<PredictionEventEntity> events = eventRepository.findAll(spec, pageable);
        return events.map(this::toEventResponse);
    }

    @Transactional(readOnly = true)
    public PredictionEventResponse getEvent(String eventId) {
        PredictionEventEntity entity = eventRepository.findByEventId(eventId)
            .orElseThrow(() -> new ResourceNotFoundException("Prediction event not found: " + eventId));
        return toEventResponse(entity);
    }

    @Transactional
    public void deleteEvent(String eventId, String actor) {
        PredictionEventEntity entity = eventRepository.findByEventId(eventId)
            .orElseThrow(() -> new ResourceNotFoundException("Prediction event not found: " + eventId));
        Map<String, Object> before = Map.of(
            "event_id", entity.getEventId(),
            "post_id", entity.getPostId(),
            "overall_triage_status", entity.getOverallTriageStatus().name(),
            "review_state", entity.getReviewState().name()
        );
        eventRepository.delete(entity);
        recordAudit(
            "prediction_event",
            eventId,
            "DELETE_PREDICTION",
            (actor == null || actor.isBlank()) ? "system" : actor,
            before,
            null
        );
    }

    @Transactional
    public HitlReviewResponse submitReview(String eventId, HitlReviewRequest req) {
        PredictionEventEntity event = eventRepository.findByEventId(eventId)
            .orElseThrow(() -> new ResourceNotFoundException("Prediction event not found: " + eventId));

        HitlEnums.ReviewState prevState = event.getReviewState();

        HitlReviewEntity review = new HitlReviewEntity();
        review.setPredictionEvent(event);
        review.setPostId(event.getPostId());
        review.setClaimId(blankToNull(req.getClaimId()));
        review.setDecisionLabel(req.getDecisionLabel());
        review.setRegulationReference(blankToNull(req.getRegulationReference()));
        review.setReviewerNote(blankToNull(req.getReviewerNote()));
        review.setReviewerId(req.getReviewerId().trim());

        HitlReviewEntity saved = reviewRepository.save(review);
        event.setReviewState(reviewStateAfterReview(event));
        eventRepository.save(event);

        recordAudit(
            "hitl_review",
            String.valueOf(saved.getId()),
            "SUBMIT_REVIEW",
            saved.getReviewerId(),
            Map.of("event_id", eventId, "event_review_state", prevState.name()),
            reviewSnapshot(saved, event.getReviewState())
        );
        return toReviewResponse(saved);
    }

    @Transactional
    public HitlReviewResponse updateReview(Long reviewId, HitlReviewRequest req) {
        HitlReviewEntity review = reviewRepository.findById(reviewId)
            .orElseThrow(() -> new ResourceNotFoundException("HITL review not found: " + reviewId));

        Map<String, Object> before = reviewSnapshot(review, review.getPredictionEvent().getReviewState());

        review.setClaimId(blankToNull(req.getClaimId()));
        review.setDecisionLabel(req.getDecisionLabel());
        review.setRegulationReference(blankToNull(req.getRegulationReference()));
        review.setReviewerNote(blankToNull(req.getReviewerNote()));
        review.setReviewerId(req.getReviewerId().trim());

        HitlReviewEntity saved = reviewRepository.save(review);
        recordAudit(
            "hitl_review",
            String.valueOf(saved.getId()),
            "UPDATE_REVIEW",
            saved.getReviewerId(),
            before,
            reviewSnapshot(saved, saved.getPredictionEvent().getReviewState())
        );
        return toReviewResponse(saved);
    }

    @Transactional(readOnly = true)
    public List<HitlReviewResponse> listReviewsForEvent(String eventId) {
        if (!eventRepository.existsByEventId(eventId)) {
            throw new ResourceNotFoundException("Prediction event not found: " + eventId);
        }
        return reviewRepository.findByPredictionEventEventIdOrderByCreatedAtDesc(eventId)
            .stream()
            .map(this::toReviewResponse)
            .toList();
    }

    @Transactional(readOnly = true)
    public List<HitlReviewResponse> listAllReviews() {
        return reviewRepository.findAllByOrderByCreatedAtDesc().stream().map(this::toReviewResponse).toList();
    }

    @Transactional(readOnly = true)
    public List<AuditLogResponse> listAuditLogs(String entityType, String entityId) {
        List<HitlAuditLogEntity> logs;
        if (entityType != null && !entityType.isBlank() && entityId != null && !entityId.isBlank()) {
            logs = auditLogRepository.findByEntityTypeAndEntityIdOrderByCreatedAtDescIdDesc(
                entityType.trim(),
                entityId.trim()
            );
        } else {
            logs = auditLogRepository.findTop200ByOrderByCreatedAtDescIdDesc();
        }
        return logs.stream()
            .map(l -> new AuditLogResponse(
                l.getId(),
                l.getEntityType(),
                l.getEntityId(),
                l.getAction(),
                l.getActor(),
                l.getBeforeState(),
                l.getAfterState(),
                l.getCreatedAt()
            ))
            .toList();
    }

    @Transactional(readOnly = true)
    public DashboardStatsResponse getStats() {
        long total = eventRepository.count();
        long queueCount = eventRepository.countByOverallTriageStatusIn(
            List.of(HitlEnums.TriageStatus.FLAGGED, HitlEnums.TriageStatus.INDETERMINATE)
        );
        long pending = eventRepository.countByReviewState(HitlEnums.ReviewState.PENDING_REVIEW);
        long reviewed = eventRepository.countByReviewState(HitlEnums.ReviewState.REVIEWED);

        Map<String, Long> byTriage = new LinkedHashMap<>();
        for (HitlEnums.TriageStatus ts : HitlEnums.TriageStatus.values()) {
            byTriage.put(ts.name(), eventRepository.countByOverallTriageStatus(ts));
        }

        Map<String, Long> byReviewState = new LinkedHashMap<>();
        for (HitlEnums.ReviewState rs : HitlEnums.ReviewState.values()) {
            byReviewState.put(rs.name(), eventRepository.countByReviewState(rs));
        }

        Map<String, Long> byDecision = new LinkedHashMap<>();
        for (Object[] row : reviewRepository.countGroupedByDecisionLabel()) {
            byDecision.put(String.valueOf(row[0]), ((Number) row[1]).longValue());
        }

        return new DashboardStatsResponse(total, queueCount, pending, reviewed, byTriage, byReviewState, byDecision);
    }

    private HitlEnums.TriageStatus computeTriageStatus(HitlEnums.InferenceStatus infStatus, List<CheckDto> checks) {
        if (infStatus == HitlEnums.InferenceStatus.FAILED) {
            return HitlEnums.TriageStatus.ERROR;
        }
        boolean hasFlagged = false;
        boolean hasIndeterminate = false;
        boolean hasError = false;
        for (CheckDto check : checks) {
            switch (check.getStatus()) {
                case "FLAGGED" -> hasFlagged = true;
                case "INDETERMINATE" -> hasIndeterminate = true;
                case "ERROR" -> hasError = true;
                default -> {}
            }
        }
        if (hasFlagged) {
            return HitlEnums.TriageStatus.FLAGGED;
        }
        if (hasIndeterminate) {
            return HitlEnums.TriageStatus.INDETERMINATE;
        }
        if (hasError || infStatus == HitlEnums.InferenceStatus.PARTIAL) {
            return HitlEnums.TriageStatus.ERROR;
        }
        return HitlEnums.TriageStatus.NOT_FLAGGED;
    }

    /** A post is reviewed once every claim has a review; a review without claim_id covers the whole post. */
    private HitlEnums.ReviewState reviewStateAfterReview(PredictionEventEntity event) {
        Set<String> unreviewed = new HashSet<>();
        for (PredictionCheckEntity check : event.getChecks()) {
            for (EvidenceDto ev : objectMapper.readValue(check.getEvidenceJson(), EVIDENCE_LIST_TYPE)) {
                if (ev.getClaimId() != null) {
                    unreviewed.add(ev.getClaimId());
                }
            }
        }
        for (HitlReviewEntity r : reviewRepository.findByPredictionEventEventIdOrderByCreatedAtDesc(event.getEventId())) {
            if (r.getClaimId() == null) {
                return HitlEnums.ReviewState.REVIEWED;
            }
            unreviewed.remove(r.getClaimId());
        }
        return unreviewed.isEmpty() ? HitlEnums.ReviewState.REVIEWED : HitlEnums.ReviewState.IN_REVIEW;
    }

    private PredictionEventResponse toEventResponse(PredictionEventEntity e) {
        List<CheckView> checkViews = e.getChecks().stream()
            .map(c -> new CheckView(
                c.getId(),
                c.getCheckType(),
                c.getStatus().name(),
                c.getConfidence(),
                c.getReason(),
                objectMapper.readValue(c.getEvidenceJson(), EVIDENCE_LIST_TYPE)
            ))
            .toList();

        List<HitlReviewResponse> reviewViews = reviewRepository
            .findByPredictionEventEventIdOrderByCreatedAtDesc(e.getEventId())
            .stream()
            .map(this::toReviewResponse)
            .toList();

        return new PredictionEventResponse(
            e.getId(),
            e.getEventId(),
            e.getSchemaVersion(),
            e.getSourceEventId(),
            e.getPostId(),
            e.getReplayRunId(),
            e.getInferenceStatus(),
            e.getModelVersion(),
            e.getProcessedAt(),
            e.getProcessingTimeMs(),
            e.getErrorCode(),
            e.getErrorMessage(),
            e.getOverallTriageStatus(),
            e.getReviewState(),
            checkViews,
            reviewViews,
            e.getCreatedAt(),
            e.getUpdatedAt()
        );
    }

    private HitlReviewResponse toReviewResponse(HitlReviewEntity r) {
        return new HitlReviewResponse(
            r.getId(),
            r.getPredictionEvent().getEventId(),
            r.getPostId(),
            r.getClaimId(),
            r.getDecisionLabel(),
            r.getRegulationReference(),
            r.getReviewerNote(),
            r.getReviewerId(),
            r.getCreatedAt(),
            r.getUpdatedAt()
        );
    }

    private Map<String, Object> reviewSnapshot(HitlReviewEntity r, HitlEnums.ReviewState eventReviewState) {
        Map<String, Object> map = new LinkedHashMap<>();
        map.put("review_id", r.getId());
        map.put("event_id", r.getPredictionEvent().getEventId());
        map.put("post_id", r.getPostId());
        map.put("claim_id", r.getClaimId());
        map.put("decision_label", r.getDecisionLabel().name());
        map.put("regulation_reference", r.getRegulationReference());
        map.put("reviewer_note", r.getReviewerNote());
        map.put("reviewer_id", r.getReviewerId());
        map.put("event_review_state", eventReviewState.name());
        return map;
    }

    private void recordAudit(
        String entityType,
        String entityId,
        String action,
        String actor,
        Object before,
        Object after
    ) {
        HitlAuditLogEntity entry = new HitlAuditLogEntity();
        entry.setEntityType(entityType);
        entry.setEntityId(entityId);
        entry.setAction(action);
        entry.setActor(actor);
        entry.setBeforeState(before == null ? null : objectMapper.writeValueAsString(before));
        entry.setAfterState(after == null ? null : objectMapper.writeValueAsString(after));
        auditLogRepository.save(entry);
    }

    private static String blankToNull(String value) {
        return (value == null || value.isBlank()) ? null : value.trim();
    }
}
