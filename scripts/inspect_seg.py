import pydicom

path = r"C:\Desktop\419 Project\2026_1_project_21\data\raw\QIN_LUNG_CT\extracted\manifest-1545169187866\LIDC-IDRI\LIDC-IDRI-0314\01-01-2000-1-NA-82159\1000.000000-QIN CT challenge alg01 run1segmentation result-73271\1-1.dcm"

ds = pydicom.dcmread(path)

print('SOPClassUID', ds.SOPClassUID)
print('Modality', getattr(ds, 'Modality', None))
print('StudyInstanceUID', getattr(ds, 'StudyInstanceUID', None))
print('SeriesInstanceUID', getattr(ds, 'SeriesInstanceUID', None))
print('NumberOfFrames', getattr(ds, 'NumberOfFrames', None))
print('Rows', getattr(ds, 'Rows', None), 'Cols', getattr(ds, 'Columns', None))
print('BitsAllocated', getattr(ds, 'BitsAllocated', None))
print('SegmentSequence length', len(getattr(ds, 'SegmentSequence', [])))
print('ReferencedSeriesSequence exists', hasattr(ds, 'ReferencedSeriesSequence'))
print('ReferencedImageSequence exists', hasattr(ds, 'ReferencedImageSequence'))
print('ContentSequence exists', hasattr(ds, 'ContentSequence'))
print('PixelData length', len(ds.PixelData) if 'PixelData' in ds else None)
