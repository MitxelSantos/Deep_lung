"""Barreras técnicas para datos de pacientes.

Reducen errores, pero no sustituyen el aval ético, la revisión jurídica ni el protocolo
de anonimización. Ver docs/datos_clinicos.md.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

IDENTIFYING_KEYWORDS = frozenset(
    """
    PatientName PatientID OtherPatientIDs OtherPatientIDsSequence OtherPatientNames
    PatientBirthDate PatientBirthTime PatientBirthName PatientMotherBirthName PatientAddress
    PatientTelephoneNumbers PatientComments PatientInsurancePlanCodeSequence IssuerOfPatientID
    MilitaryRank Occupation AccessionNumber StudyID StudyDate SeriesDate AcquisitionDate
    ContentDate AcquisitionDateTime StudyTime SeriesTime AcquisitionTime ContentTime
    InstanceCreationDate InstanceCreationTime AdmissionID AdmittingDate AdditionalPatientHistory
    ReferringPhysicianName PerformingPhysicianName NameOfPhysiciansReadingStudy
    PhysiciansOfRecord RequestingPhysician OperatorsName InstitutionName InstitutionAddress
    InstitutionalDepartmentName StationName DeviceSerialNumber RequestAttributesSequence
    StudyComments ImageComments
    """.split()
)


# Código de paciente del protocolo de anonimización (DL-P0001): el anonimizador lo escribe en
# PatientID y PatientName en lugar del nombre y el documento. Solo se acepta el código completo,
# así que «DL-P0001 Juan» o un documento siguen marcándose.
STUDY_CODE = re.compile(r"DL-P\d{4,6}")
STUDY_CODE_KEYWORDS = frozenset({"PatientID", "PatientName"})


class PrivacyError(RuntimeError):
    """Se intentó usar datos de pacientes sin cumplir las condiciones."""


@dataclass(frozen=True)
class DataPolicy:
    dataset: str
    is_clinical: bool
    approval_ref: str | None = None  # referencia del aval, nunca datos de pacientes


PUBLIC = {name: DataPolicy(name, is_clinical=False) for name in ("luna16", "lndb")}
# Conjuntos de cubos sacados de otro: heredan su política.
DERIVED = {"luna16_dificiles": "luna16"}

# Raíces de SeriesInstanceUID de conjuntos públicos que su archivo ya anonimizó. Sus campos de
# identidad traen valores ficticios (en LIDC-IDRI, PatientID «LIDC-IDRI-0721» y fechas del año
# 2000), así que los campos presentes no indican datos reales. Un estudio del hospital no lleva
# estas raíces. El punto final evita que una raíz más larga, como «...6001» seguido de «0.»,
# pase por buena.
PUBLIC_DICOM_ROOTS = {"1.3.6.1.4.1.14519.5.2.1.6279.6001.": "LIDC-IDRI (TCIA)"}


def policy_for(dataset: str) -> DataPolicy:
    source = DERIVED.get(dataset, dataset)
    if source not in PUBLIC:
        raise ValueError(f"{dataset}: conjunto no registrado como público")
    return PUBLIC[source]


def hospital_site() -> bool:
    """Si este equipo está marcado como del hospital (DEEPLUNG_SITE=hospital)."""
    return os.environ.get("DEEPLUNG_SITE") == "hospital"


def require_allowed(policy: DataPolicy) -> None:
    """Datos clínicos: solo con aval y en un equipo marcado como del hospital.

    El equipo se marca con DEEPLUNG_SITE=hospital. Por defecto se deniega, así que una GPU
    alquilada solo puede abrir conjuntos públicos.
    """
    if not policy.is_clinical:
        return
    if not (policy.approval_ref or "").strip():
        raise PrivacyError(f"{policy.dataset}: falta la referencia del aval escrito")
    if not hospital_site():
        raise PrivacyError(f"{policy.dataset}: solo se puede abrir en un equipo del hospital")


def public_dicom_source(series_uid: str) -> str | None:
    """Nombre del conjunto público al que pertenece una serie DICOM, o None."""
    for root, name in PUBLIC_DICOM_ROOTS.items():
        if series_uid.startswith(root):
            return name
    return None


def _is_empty(value) -> bool:
    return value is None or (hasattr(value, "__len__") and len(value) == 0)


def remaining_identifiers(dataset) -> list[str]:
    """Lista los campos de riesgo que aún tienen valor en un Dataset de pydicom.

    Recorre también las secuencias anidadas y los campos privados. Devuelve nombres de
    campos, nunca valores. Una lista vacía no demuestra que el estudio esté anonimizado: no
    revisa los UID ni el texto escrito sobre la imagen.
    """
    found = set()
    for element in dataset.iterall():
        if _is_empty(element.value):
            continue
        if element.tag.is_private:
            found.add("PrivateTag")
        elif element.keyword in IDENTIFYING_KEYWORDS:
            code = element.keyword in STUDY_CODE_KEYWORDS
            if not (code and STUDY_CODE.fullmatch(str(element.value).strip())):
                found.add(element.keyword)
        elif element.keyword == "BurnedInAnnotation" and str(element.value).upper() != "NO":
            found.add("BurnedInAnnotation")
    return sorted(found)


# Texto libre que puede traer nombres: la verificación lo lista para revisarlo a mano.
FREE_TEXT_KEYWORDS = frozenset(
    """
    StudyDescription SeriesDescription ProtocolName RequestedProcedureDescription
    PerformedProcedureStepDescription
    """.split()
)
STANDARD_UID_ROOT = "1.2.840.10008."  # UID que define la norma DICOM: clases, sintaxis
SECONDARY_CAPTURE = "1.2.840.10008.5.1.4.1.1.7"


def _roots(allowed_roots) -> tuple[str, ...]:
    """Raíces terminadas en punto, para que «1.2.3» no acepte «1.2.34...»."""
    return tuple(r if r.endswith(".") else r + "." for r in allowed_roots)


def unregenerated_uids(dataset, allowed_roots) -> list[str]:
    """Campos UID que no empiezan con una raíz permitida: nombres de campos, nunca valores.

    Tras anonimizar, los UID de estudio, serie, imagen y marco de referencia deben ser nuevos,
    creados con la raíz del anonimizador. Los UID de la norma (1.2.840.10008.) no identifican
    a nadie y se aceptan. ImplementationClassUID solo identifica el programa y no se revisa.
    """
    roots = _roots(allowed_roots)
    elements = list(dataset.iterall())
    meta = getattr(dataset, "file_meta", None)
    if meta is not None and "MediaStorageSOPInstanceUID" in meta:
        elements.append(meta["MediaStorageSOPInstanceUID"])
    found = set()
    for element in elements:
        if element.VR != "UI" or _is_empty(element.value):
            continue
        values = [element.value] if isinstance(element.value, str) else list(element.value)
        for value in values:
            uid = str(value)
            if uid.startswith(STANDARD_UID_ROOT) or uid.startswith(roots):
                continue
            found.add("UID privado" if element.tag.is_private else element.keyword or "UID")
    return sorted(found)


def series_exclusion(dataset) -> list[str]:
    """Motivos por los que una imagen no es de una serie axial original de TC."""
    reasons = []
    if str(dataset.get("Modality", "")) != "CT":
        reasons.append("no es TC")
    if str(dataset.get("SOPClassUID", "")) == SECONDARY_CAPTURE:
        reasons.append("captura secundaria")
    value = dataset.get("ImageType") or []
    image_type = [str(v).upper() for v in ([value] if isinstance(value, str) else value)]
    if "LOCALIZER" in image_type:
        reasons.append("localizador")
    elif image_type and image_type[0] != "ORIGINAL":
        reasons.append("imagen derivada")
    return reasons


def audit_dataset(dataset, allowed_roots) -> dict[str, list[str]]:
    """Revisión de un DICOM que ya debería estar anonimizado. Solo nombres, nunca valores.

    «identidad», «uid» y «serie» lo rechazan; «avisos» se revisa a mano. No sustituye la
    revisión visual del texto escrito sobre la imagen que pide el protocolo.
    """
    warnings = []
    if str(dataset.get("PatientIdentityRemoved", "")).upper() != "YES":
        warnings.append("sin PatientIdentityRemoved=YES")
    warnings += [
        f"texto libre: {e.keyword}"
        for e in dataset.iterall()
        if e.keyword in FREE_TEXT_KEYWORDS and not _is_empty(e.value)
    ]
    return {
        "identidad": remaining_identifiers(dataset),
        "uid": unregenerated_uids(dataset, allowed_roots),
        "serie": series_exclusion(dataset),
        "avisos": sorted(set(warnings)),
    }


def require_deidentified(dataset) -> None:
    fields = remaining_identifiers(dataset)
    if fields:
        raise PrivacyError("El DICOM conserva campos de riesgo: " + ", ".join(fields))
