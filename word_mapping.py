from collections import OrderedDict

# # OntoNotes
ONTONOTES_WORD_MAP = OrderedDict()

ONTONOTES_WORD_MAP['O'] = 'none'

ONTONOTES_WORD_MAP['ORG'] = 'organization'
ONTONOTES_WORD_MAP['NORP'] = 'country'
ONTONOTES_WORD_MAP['ORDINAL'] = 'number'
ONTONOTES_WORD_MAP['WORK_OF_ART'] = 'art'
ONTONOTES_WORD_MAP['QUANTITY'] = 'quantity'
ONTONOTES_WORD_MAP['LAW'] = 'law'

ONTONOTES_WORD_MAP['GPE'] = 'nation'
ONTONOTES_WORD_MAP['CARDINAL'] = 'cardinal'
ONTONOTES_WORD_MAP['PERCENT'] = 'percent'
ONTONOTES_WORD_MAP['TIME'] = 'time'
ONTONOTES_WORD_MAP['EVENT'] = 'event'
ONTONOTES_WORD_MAP['LANGUAGE'] = 'language'

ONTONOTES_WORD_MAP['PERSON'] = 'person'
ONTONOTES_WORD_MAP['DATE'] = 'date'
ONTONOTES_WORD_MAP['MONEY'] = 'money'
ONTONOTES_WORD_MAP['LOC'] = 'location'
ONTONOTES_WORD_MAP['FAC'] = 'facility'
ONTONOTES_WORD_MAP['PRODUCT'] = 'product'


# # CoNLL 03
CONLL_WORD_MAP = OrderedDict()

CONLL_WORD_MAP['O'] = 'none'

CONLL_WORD_MAP['ORG'] = 'organization'
CONLL_WORD_MAP['PER'] = 'person'
CONLL_WORD_MAP['LOC'] = 'location'
CONLL_WORD_MAP['MISC'] = 'miscellaneous'


                            

# # I2B2
I2B2_WORD_MAP = OrderedDict()

I2B2_WORD_MAP['O'] = 'none'

I2B2_WORD_MAP['DATE'] = 'date' #
I2B2_WORD_MAP['AGE'] = 'age' #
I2B2_WORD_MAP['STATE'] = 'state' #
I2B2_WORD_MAP['PATIENT'] = 'people'
I2B2_WORD_MAP['DOCTOR'] = 'doctor'
I2B2_WORD_MAP['MEDICALRECORD'] = 'number'
I2B2_WORD_MAP['HOSPITAL'] = 'hospital'
I2B2_WORD_MAP['PHONE'] = 'phone'
I2B2_WORD_MAP['IDNUM'] = 'id'
I2B2_WORD_MAP['USERNAME'] = 'name'

I2B2_WORD_MAP['STREET'] = 'street'
I2B2_WORD_MAP['CITY'] = 'city'
I2B2_WORD_MAP['ZIP'] = 'zip'
I2B2_WORD_MAP['EMAIL'] = 'email'
I2B2_WORD_MAP['PROFESSION'] = 'profession'
I2B2_WORD_MAP['COUNTRY'] = 'country'
I2B2_WORD_MAP['ORGANIZATION'] = 'organization'
I2B2_WORD_MAP['FAX'] = 'ip'
I2B2_WORD_MAP['LOCATION-OTHER'] = 'location' #=
I2B2_WORD_MAP['DEVICE'] = 'device' #=

I2B2_WORD_MAP['BIOID'] = 'bio'
I2B2_WORD_MAP['HEALTHPLAN'] = 'plan'
I2B2_WORD_MAP['URL'] = 'link'


